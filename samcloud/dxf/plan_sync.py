# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor 2D DXF written from the plan model: DXF = IFC from one source.

The clean plan (``samcloud.ortho``) caches its own vector drawing (``result.json``) and, beside it, ``plan_model.json``
(the model the AI assistant edits).  The IFC is built from ``plan_model.json`` by :func:`samcloud.bim.scene_builder.build_scene`.
Without this module the 2D DXF stayed the cached orthophoto drawing plus a geometric patch, so DXF and IFC could disagree
(other wall split, deleted items left in the DXF, label heights from the raster, mesh items without a symbol).

:func:`sync_result_with_plan` redraws every *modelled* element of the cached result from the very scene the IFC export
builds, keeps the pipeline's layer convention (Cyclone / export profiles stay valid) and tags each entity with the
element it belongs to:

* walls (``A-WALL`` outline + ``A-WALL-PATT`` poché): one closed outline per IFC wall body (``IfcWall`` footprint after the
  join cuts), the IFC opening voids cut out; ``_element_members`` lists the plan walls merged into the body;
* doors / windows / passages (``A-DOOR`` / ``A-WIND``): drawn by the pipeline's own ``opening_entities`` (door block with arc
  and leaf, window block, mullions, labels) at the IFC opening (host wall axis, position and width after the join cuts);
* rooms (``A-AREA`` outline, ``A-ANNO`` label): one outline per IFC space (room clipped by the walls) and the label
  "Name  12.3 m²" with the IFC area;
* furniture (``A-FURN`` / ``A-EINB`` / ``A-OBEN`` / ``P-SANI`` / assistant layers): the IFC footprint on the item's layer,
  upper cabinets with the cross, mesh items (monitors, TV ...) as an oriented rectangle plus a symbol, catalogue blocks
  (WC, washbasin, sink, cooktop, bathtub) and detail lines of the pipeline kept when they belong to the item, one label
  per item "Name h=<top above floor>" (chairs only "Stuhl") with the IFC body heights.

Entities on these layers that belong to no IFC element (a deleted item, a run label of the old drawing) are dropped.
Everything else (stairs, columns, ceiling objects, background) stays the cached drawing.  Every synced entity carries
``_element_id`` (plan / IFC tag, e.g. ``W032``, ``O003``, ``R002``, ``F052``), ``_ifc_class`` and ``_ifc_guid`` (the IFC
GlobalId); :mod:`samcloud.dxf.writer` writes them as XDATA ``SAMCLOUD`` so CAD, the AI dossier and the checks can map
every DXF entity to its IFC element.  Texts stay pipeline German; the export translation handles the language.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from shapely.affinity import scale, translate
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from samcloud.dxf.text_language import names_entry

LOGGER = logging.getLogger(__name__)

WALL_LAYER, WALL_HATCH_LAYER = "A-WALL", "A-WALL-PATT"
DOOR_LAYER, WINDOW_LAYER = "A-DOOR", "A-WIND"
AREA_LAYER, ANNO_LAYER = "A-AREA", "A-ANNO"
DETAIL_LAYER = "A-FURN-DETL"
OVERHEAD_LAYER = "A-WALL-OVHD"  # wall bodies above an opening (lintel over a passage): dashed outline
OVERHEAD_STYLE = {"color": 8, "linetype": "DASHED", "lineweight": 18}
UPPER_LAYER = "A-OBEN"
FURNITURE_LAYERS = ("A-FURN", "A-EINB", "A-OBEN", "P-SANI", "A-FURN-DETL")
LABEL_ON_OWN_LAYER = (
    "A-EINB",
    "A-OBEN",
)  # built-ins keep their texts on their own layer (pipeline convention)
DISPLAY_KINDS = frozenset(
    {"monitor", "screen", "television", "tv", "display", "computer monitor"}
)
CHAIR_KINDS = frozenset({"chair", "stuhl", "office chair", "armchair"})
SELF_NAMING_BLOCKS = ("KITCHEN_SINK", "COOKTOP", "SINK", "STOVE")

DEFAULT_FURNITURE_TEXT_M = 0.08
DEFAULT_ROOM_TEXT_M = 0.15
MESH_MIN_DEPTH_M = 0.01  # only so that a shape without depth stays a rectangle: a thin screen is drawn as deep as in the IFC
OWNER_REACH_M = 0.05  # a detail line / free text belongs to an item when it lies inside its footprint grown by this
INSERT_REACH_M = (
    0.15  # a catalogue block origin (a corner) may lie this far outside its item
)
INSERT_KIND_REACH_M = 1.0  # a block named like the item's catalogue kind belongs to the nearest such item within this
LABEL_KEEP_REACH_M = 0.5  # an old label is kept at its (collision-free) place when it lies this close to the new item
DETAIL_KEEP_IOU = 0.85  # kept for compatibility; the old "drop when the outline changed" decision is now a fit to the new footprint
FOOTPRINT_CHANGE_TOL_M = 0.005  # an old and a new item footprint closer than this (Hausdorff) count as unchanged
DETAIL_EDGE_TOL_M = 0.01  # an old detail end this close to the old footprint boundary is extended to the new boundary
DETAIL_FIT_EPS_M = 0.0001  # pad the new footprint when clipping: detail lines often lie exactly on its boundary (0.1 mm)
OPENING_TEMPLATE_REACH_M = 0.35
MIN_PIECE_M2 = 0.001
SECOND_SPACE_LABEL_M2 = 2.0
SEAM_TOLERANCE_M = 1e-5  # a wall edge closer than this to a neighbour body is a shared seam (not drawn on A-WALL)
ELEMENT_KEYS = ("_element_id", "_ifc_class", "_ifc_guid", "_element_members")


# ------------------------------------------------------------------------------------------------------------ helpers
def _poly(points: Any, holes: Any = None) -> Polygon | None:
    try:
        polygon = Polygon(
            [(float(p[0]), float(p[1])) for p in points],
            [[(float(p[0]), float(p[1])) for p in h] for h in (holes or [])],
        )
    except (TypeError, ValueError, IndexError):
        return None
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if polygon.geom_type == "MultiPolygon":
        polygon = max(polygon.geoms, key=lambda g: g.area)
    return polygon if isinstance(polygon, Polygon) and not polygon.is_empty else None


def _polygons(geometry: Any) -> list[Polygon]:
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    return [
        g
        for g in getattr(geometry, "geoms", [])
        if g.geom_type == "Polygon" and not g.is_empty
    ]


def _ring(polygon: Polygon) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in list(polygon.exterior.coords)[:-1]]


def _holes(polygon: Polygon) -> list[list[list[float]]]:
    return [
        [[float(x), float(y)] for x, y in list(ring.coords)[:-1]]
        for ring in polygon.interiors
    ]


def _lines(geometry: Any) -> list[Any]:
    """The line strings of a (multi) line geometry, merged where they touch."""
    from shapely.ops import linemerge

    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "LineString":
        return [geometry]
    parts = [
        g
        for g in getattr(geometry, "geoms", [])
        if g.geom_type in ("LineString", "LinearRing") and not g.is_empty
    ]
    if not parts:
        return []
    merged = linemerge(parts)
    return (
        [merged]
        if merged.geom_type == "LineString"
        else [g for g in merged.geoms if not g.is_empty]
    )


def _text_width(text: str, height: float) -> float:
    return max(1, len(str(text))) * 0.85 * height  # wide CAD / viewer fonts


def _text_box(
    anchor: Point, text: str, height: float, rotation: float = 0.0
) -> Polygon:
    """Approximate box of a middle-centred single-line text rotated by ``rotation`` degrees."""
    from shapely import affinity

    half_w, half_h = _text_width(text, height) / 2.0, height * 0.6
    box = Polygon(
        [
            (anchor.x - half_w, anchor.y - half_h),
            (anchor.x + half_w, anchor.y - half_h),
            (anchor.x + half_w, anchor.y + half_h),
            (anchor.x - half_w, anchor.y + half_h),
        ]
    )
    return affinity.rotate(box, rotation, origin=anchor) if rotation else box


def _readable(angle: float) -> float:
    """An angle in degrees turned into (-90, 90] so the text never stands on its head."""
    angle = (float(angle) + 180.0) % 360.0 - 180.0
    if angle > 90.0:
        angle -= 180.0
    elif angle <= -90.0:
        angle += 180.0
    return angle


def _iou(a: Polygon | None, b: Polygon | None) -> float:
    if a is None or b is None:
        return 0.0
    try:
        union = a.union(b).area
        return float(a.intersection(b).area / union) if union > 0 else 0.0
    except Exception:  # noqa: BLE001 - degenerate shapes never match
        return 0.0


def _entity_points(entity: dict[str, Any]) -> list[tuple[float, float]]:
    points: list[Any] = []
    for key in ("points", "fit_points"):
        points.extend(entity.get(key) or [])
    for key in ("start", "end", "point", "center"):
        if entity.get(key) is not None:
            points.append(entity[key])
    out = []
    for p in points:
        try:
            out.append((float(p[0]), float(p[1])))
        except (TypeError, ValueError, IndexError):
            continue
    return out


def _line_coords(entity: dict[str, Any]) -> list[tuple[float, float]] | None:
    """The ordered points of an open detail line (``polyline`` points or a ``line`` start/end), else None."""
    kind = entity.get("type")
    try:
        if kind == "line":
            start, end = entity.get("start"), entity.get("end")
            if start is None or end is None:
                return None
            return [(float(start[0]), float(start[1])), (float(end[0]), float(end[1]))]
        if kind == "polyline":
            points = entity.get("points")
            if not points or len(points) < 2:
                return None
            return [(float(p[0]), float(p[1])) for p in points]
    except (TypeError, ValueError, IndexError):
        return None
    return None


def _footprint_changed(
    old: Polygon | None, new: Polygon | None, tolerance: float
) -> bool:
    """Whether the matched old outline and the new IFC footprint differ by more than ``tolerance`` (no old outline = changed)."""
    if old is None or new is None:
        return True
    try:
        return float(old.hausdorff_distance(new)) > tolerance
    except Exception:  # noqa: BLE001 - degenerate shapes are treated as changed
        return True


def _extend_to_boundary(
    point: Any, neighbour: Any, shape: Polygon, require_inside: bool, padding: float
) -> tuple[float, float] | None:
    """Point where the ray from ``neighbour`` through ``point`` meets the boundary of ``shape`` before leaving it.

    ``point`` must lie on/inside ``shape``.  With ``require_inside`` the ray is only followed while it still stays on the
    footprint (so a line already ending at the edge is left unchanged); otherwise the first forward boundary crossing is
    used, which extends an edge end that now lies inside a grown footprint.  The footprint is padded by ``padding`` so a
    ray running exactly along the boundary (a detail line drawn on the outline edge) still meets a boundary."""
    from shapely.geometry import LineString

    try:
        p = np.asarray(point[:2], dtype=float)
        n = np.asarray(neighbour[:2], dtype=float)
        delta = p - n
        length = float(np.linalg.norm(delta))
        if not np.isfinite(length) or length <= 1e-12:
            return None
        unit = delta / length
        x0, y0, x1, y1 = shape.bounds
        diagonal = float(math.hypot(x1 - x0, y1 - y0))
        pad = max(float(padding), diagonal * 1e-9, 1e-12)
        padded = shape.buffer(pad)
        probe = pad
        if not padded.covers(Point(float(p[0]), float(p[1]))):
            return None  # the end is outside the new footprint: clipping trims it
        if require_inside and not shape.buffer(probe * 0.5).covers(
            Point(float(p[0] + unit[0] * probe), float(p[1] + unit[1] * probe))
        ):
            return None  # already at the new edge: nothing to extend
        reach = diagonal * 2.0 + length + 1.0
        ray = LineString(
            [
                (float(p[0]), float(p[1])),
                (float(p[0] + unit[0] * reach), float(p[1] + unit[1] * reach)),
            ]
        )
        hits = padded.boundary.intersection(ray)
    except Exception:  # noqa: BLE001 - a degenerate ray never extends
        return None
    if hits.is_empty:
        return None
    candidates: list[tuple[float, float]] = []

    def collect(geometry: Any) -> None:
        if geometry.is_empty:
            return
        kind = geometry.geom_type
        if kind == "Point":
            candidates.append((float(geometry.x), float(geometry.y)))
        elif kind in ("LineString", "LinearRing"):
            candidates.extend((float(x), float(y)) for x, y in geometry.coords)
        else:  # MultiPoint / MultiLineString / GeometryCollection
            for part in getattr(geometry, "geoms", []):
                collect(part)

    collect(hits)
    best: tuple[float, tuple[float, float]] | None = None
    for x, y in candidates:
        along = float((x - p[0]) * unit[0] + (y - p[1]) * unit[1])
        if along <= probe:
            continue
        if best is None or along < best[0]:
            best = (along, (x, y))
    return best[1] if best is not None else None


def ifc_guid(element_id: str) -> str:
    """IFC GlobalId of a scene element id (the same rule as the IFC export); '' without ifcopenshell."""
    try:
        from samcloud.bim.core.ifc.ids import guid_from_uuid, uuid_of

        return guid_from_uuid(uuid_of(str(element_id)))
    except Exception:  # noqa: BLE001 - the plan id still links DXF and IFC
        return ""


def _median(values: list[Any], default: float) -> float:
    numbers = [float(v) for v in values if v is not None]
    return float(np.median(numbers)) if numbers else default


def _names(item: Any) -> set[str]:
    return {
        str(getattr(item, key, "") or "").strip().lower()
        for key in ("semantic_label", "label", "catalogue_kind")
    }


def _label_name(item: Any) -> str:
    """Item label for the DXF text (pipeline German); a raw catalogue key such as ``upper_cabinet`` becomes its German name."""
    label = str(getattr(item, "label", None) or "Möbel").strip() or "Möbel"
    if "_" in label and label == label.lower() and " " not in label:
        try:
            from samcloud.dxf.text_language import translate_text

            named = translate_text(label.replace("_", " "), "de")
            if named != label.replace("_", " "):
                return named
        except Exception:  # noqa: BLE001 - the key itself stays readable
            pass
    return label


def furniture_label_text(item: Any, top_m: float) -> str:
    """Pipeline label format: "Stuhl" for a chair, else "Name h=0.76" (h = top of the body above the storey floor)."""
    if _names(item) & CHAIR_KINDS:
        return _label_name(item)
    return f"{_label_name(item)} h={max(0.0, float(top_m)):.2f}"


# -------------------------------------------------------------------------------------------------------------- scene
def build_level_scene(plan: Any) -> Any:
    """The IFC scene of the level, built exactly like the IFC export (``samcloud.bim.export``: ``build_scene(plan)``)."""
    from samcloud.bim.scene_builder import build_scene

    return build_scene(plan)


def _wall_geometries(scene: Any) -> dict[str, Any]:
    """The finished wall bodies of the scene, the ones the IFC writer takes: joined, under the ceilings, without what stands in a
    flight of stairs or in another wall."""
    from samcloud.bim.core.geometry import compute_scene_geometry

    return compute_scene_geometry(scene).walls


def _standing(geometry: Any) -> Any:
    """Plan outline (metres) of what stands of a wall: its footprint, or the parts left of it."""
    if not geometry.top_faces:
        return _poly(geometry.footprint)
    ox, oy = geometry.origin
    return translate(unary_union([face.outline for face in geometry.top_faces]), ox, oy)


def _members(wall: Any) -> list[str]:
    for note in getattr(wall, "notes", []) or []:
        if str(note).startswith("merged plan pieces:"):
            return [
                part.strip()
                for part in str(note).split(":", 1)[1].split(",")
                if part.strip()
            ]
    return [str(wall.tag or wall.name)]


def _tags(element: Any, members: list[str] | None = None) -> dict[str, Any]:
    tags: dict[str, Any] = {
        "_element_id": str(element.tag or element.name),
        "_ifc_class": str(element.ifc_class or ""),
        "_ifc_guid": ifc_guid(element.id),
    }
    if members and members != [tags["_element_id"]]:
        tags["_element_members"] = list(members)
    return tags


def opening_void(
    opening: Any, by_id: dict[str, Any], geometries: dict[str, Any], upm: float
) -> tuple[Polygon, np.ndarray, np.ndarray, float, float, Any] | None:
    """(void polygon in plan units, centre (m), axis, width (m), thickness (m), host wall) of an IFC opening on its host wall
    (axis position and width after the join cuts, across the full body between both faces)."""
    host = by_id.get(opening.params.host_wall_id)
    if host is None:
        return None
    start, end = (
        np.asarray(host.params.start, dtype=float),
        np.asarray(host.params.end, dtype=float),
    )
    length = float(np.linalg.norm(end - start))
    if length <= 1e-9:
        return None
    axis = (end - start) / length
    normal = np.asarray((-axis[1], axis[0]))
    geometry = geometries.get(host.id)
    thickness = float(host.params.thickness)
    lo, hi = -thickness / 2.0, thickness / 2.0
    if geometry is not None:
        lo, hi = float(geometry.offset_right), float(geometry.offset_left)
    centre_axis = start + axis * float(opening.params.position_along_axis)
    half = float(opening.params.width) / 2.0
    margin = 0.01
    corners = [
        centre_axis + axis * a + normal * b
        for a, b in (
            (-half, lo - margin),
            (half, lo - margin),
            (half, hi + margin),
            (-half, hi + margin),
        )
    ]
    void = Polygon([(float(c[0]) * upm, float(c[1]) * upm) for c in corners])
    centre = centre_axis + normal * ((lo + hi) / 2.0)
    return void, centre, axis, float(opening.params.width), float(hi - lo), host


# ------------------------------------------------------------------------------------------------------------- engine
class _Sync:
    def __init__(self, result: Any, plan: Any, scene: Any) -> None:
        from samcloud.bim.core.model import (
            FurnitureElement,
            OpeningElement,
            SpaceElement,
            WallElement,
        )

        self.result, self.plan, self.scene = result, plan, scene
        self.upm = float(getattr(plan, "units_per_metre", None) or 1.0)
        self.layers: dict[str, list[dict[str, Any]]] = {
            name: list(entities) for name, entities in result.layers.items()
        }
        self.old = {name: list(entities) for name, entities in result.layers.items()}
        self.touched: set[str] = set()
        self.blocks: set[str] = set(result.blocks)
        self.report: dict[str, Any] = {
            "walls": {},
            "openings": {},
            "rooms": {},
            "furniture": {},
            "dropped": {},
            "warnings": [],
        }
        self.room_labels: list[dict[str, Any]] = []
        self.overhead: list[dict[str, Any]] = []
        elements = list(scene.elements.values())
        self.walls = sorted(
            [e for e in elements if isinstance(e, WallElement)],
            key=lambda e: str(e.tag),
        )
        self.openings = sorted(
            [e for e in elements if isinstance(e, OpeningElement)],
            key=lambda e: str(e.tag),
        )
        self.fillings = {
            str(e.tag): e
            for e in elements
            if e.ifc_class in ("IfcDoor", "IfcWindow") and getattr(e, "tag", None)
        }
        self.spaces = sorted(
            [e for e in elements if isinstance(e, SpaceElement)],
            key=lambda e: str(e.tag),
        )
        self.plan_furniture = {
            str(item.id): item for item in getattr(plan, "furniture", [])
        }
        self.items = {
            str(e.tag): (e, self.plan_furniture[str(e.tag)])
            for e in elements
            if isinstance(e, FurnitureElement) and str(e.tag) in self.plan_furniture
        }
        self.by_id = {e.id: e for e in elements}
        storeys = list(scene.storeys.values())
        self.elevation = (
            float(storeys[0].elevation)
            if storeys
            else float(getattr(plan, "floor_z", 0.0)) / self.upm
        )
        self.geometries = _wall_geometries(scene)
        self.manual_layers = self._assistant_layers()

    def _set(self, layer: str, entities: list[dict[str, Any]]) -> None:
        self.layers[layer] = entities
        self.touched.add(layer)

    def _to_plan(self, points: Any) -> list[list[float]]:
        return [[float(p[0]) * self.upm, float(p[1]) * self.upm] for p in points]

    # ------------------------------------------------------------------------------------------------------ walls
    def _opening_void(
        self, opening: Any
    ) -> tuple[Polygon, np.ndarray, np.ndarray, float, float, Any] | None:
        return opening_void(opening, self.by_id, self.geometries, self.upm)

    def walls_and_hatch(self) -> None:
        """One poché hatch per IFC wall body (``A-WALL-PATT``, closed, opening voids cut out) and its outline lines (``A-WALL``):
        the body boundary without the edges it shares with a neighbour body, so joined walls show no seam, like the
        orthophoto drawing, yet every line belongs to exactly one wall."""
        voids: dict[str, list[Polygon]] = {}
        for opening in self.openings:
            found = self._opening_void(opening)
            if found is not None:
                voids.setdefault(found[5].id, []).append(found[0])
        template = next(
            (
                e
                for e in self.old.get(WALL_LAYER, [])
                if e.get("type") == "polyline" and e.get("closed")
            ),
            {},
        )
        flags = {
            k: v for k, v in template.items() if k in ("_double_wall", "_axis_snapped")
        }
        minimum = MIN_PIECE_M2 * self.upm * self.upm
        pieces: list[tuple[Polygon, dict[str, Any]]] = []
        for wall in self.walls:
            geometry = self.geometries.get(wall.id)
            if geometry is None or len(geometry.footprint) < 3:
                self.report["warnings"].append(
                    f"wall {wall.tag}: no footprint, not drawn"
                )
                continue
            body = _standing(geometry)
            if body is None or body.is_empty or geometry.length <= 0.0:
                continue
            body = scale(body, self.upm, self.upm, origin=(0.0, 0.0))
            if voids.get(wall.id):
                body = body.difference(unary_union(voids[wall.id]))
            body = body.buffer(1e-7 * self.upm, join_style=2).buffer(
                -1e-7 * self.upm, join_style=2
            )
            members = _members(wall)
            tags = _tags(wall, members)
            kept = [
                piece
                for piece in sorted(_polygons(body), key=lambda p: -p.area)
                # A skew window jamb can leave a small triangular reveal
                # with appreciable width. Keep it, but discard thin slivers.
                if piece.area >= minimum or (
                    any(piece.distance(void) <= SEAM_TOLERANCE_M * self.upm for void in voids.get(wall.id, ()))
                    and not piece.buffer(-0.005 * self.upm).is_empty
                )
            ]
            if not kept:
                # a wall body that is all opening (the lintel above a passage): drawn as an overhead outline, dashed
                uncut = _poly(self._to_plan(geometry.footprint))
                if uncut is not None:
                    self.overhead.append(
                        {
                            "type": "polyline",
                            "points": _ring(uncut),
                            "closed": True,
                            "holes": [],
                            "_overhead": True,
                            **tags,
                        }
                    )
            pieces.extend((piece, tags) for piece in kept)
            self.report["walls"][str(wall.tag)] = members
        hatches = [
            {"type": "hatch", "points": _ring(piece), "holes": _holes(piece), **tags}
            for piece, tags in pieces
        ]
        outlines: list[dict[str, Any]] = []
        seam = SEAM_TOLERANCE_M * self.upm
        grown = [piece.buffer(seam, join_style=2) for piece, _tags_unused in pieces]
        for index, (piece, tags) in enumerate(pieces):
            neighbours = [
                grown[other]
                for other in range(len(pieces))
                if other != index and grown[other].intersects(piece)
            ]
            boundary = piece.boundary
            if neighbours:
                boundary = boundary.difference(unary_union(neighbours))
            for line in _lines(boundary):
                coords = [[float(x), float(y)] for x, y in line.coords]
                if len(coords) < 2 or line.length < seam * 4:
                    continue
                closed = len(coords) > 3 and coords[0] == coords[-1]
                outlines.append(
                    {
                        "type": "polyline",
                        "points": coords[:-1] if closed else coords,
                        "closed": closed,
                        **flags,
                        **tags,
                    }
                )
        self._set(WALL_LAYER, outlines)
        if WALL_HATCH_LAYER in self.layers or hatches:
            self._set(WALL_HATCH_LAYER, hatches)
        if self.overhead or OVERHEAD_LAYER in self.layers:
            self._set(OVERHEAD_LAYER, list(self.overhead))

    # --------------------------------------------------------------------------------------------------- openings
    def openings_symbols(self) -> None:
        from samcloud.ortho.vector.indoor import Opening, opening_entities

        plan_openings = {str(o.id): o for o in getattr(self.plan, "openings", [])}
        old_entities = [
            e for layer in (DOOR_LAYER, WINDOW_LAYER) for e in self.old.get(layer, [])
        ]
        doors: list[dict[str, Any]] = []
        windows: list[dict[str, Any]] = []
        drawn: set[str] = set()
        for opening in self.openings:
            plan_opening = plan_openings.get(str(opening.tag))
            found = self._opening_void(opening)
            if plan_opening is None or found is None:
                continue
            _void, centre, axis, width, thickness, host = found
            plan_axis = np.asarray(
                (math.cos(plan_opening.axis_angle), math.sin(plan_opening.axis_angle))
            )
            if float(np.dot(axis, plan_axis)) < 0:
                axis = -axis
            normal = np.asarray((-axis[1], axis[0]))
            template = self._opening_template(old_entities, plan_opening)
            kind = {"door": "DOOR", "window": "WINDOW"}.get(
                plan_opening.kind, "passage"
            )
            leaf_detected = plan_opening.leaf_detected
            if kind == "DOOR" and template.get("label") and not template.get("insert"):
                leaf_detected = False  # the pipeline drew this door without a leaf: keep it that way
            swing = (
                plan_opening.swing_side
                if plan_opening.swing_side in (1, -1)
                else template.get("_swing_side")
            )
            swing = 1 if swing not in (1, -1) else int(swing)
            spec = Opening(
                kind=kind,
                center=(float(centre[0]) * self.upm, float(centre[1]) * self.upm),
                width=width * self.upm,
                axis_angle=float(math.atan2(axis[1], axis[0])),
                wall_thickness=thickness * self.upm,
                evidence=str(plan_opening.evidence or "gap"),
                leaf_angle_deg=plan_opening.leaf_angle_deg,
                leaf_mode=template.get("_leaf_mode"),
                hinge_side=plan_opening.hinge_side or template.get("_hinge_side"),
                swing_side=swing,
                leaf_detected=leaf_detected,
                sill_m=float(plan_opening.sill_m),
                # a door's head is the IFC one (standard door heights are applied when the scene is built)
                head_m=(
                    float(opening.params.sill_height) + float(opening.params.height)
                    if plan_opening.kind == "door"
                    else float(plan_opening.head_m)
                ),
                mullion_u=tuple(float(v) for v in plan_opening.mullion_u or ()),
                glazed=bool(plan_opening.glazed),
                confidence=plan_opening.confidence,
            )
            entities = opening_entities(
                [spec], None, width_scale=1.0 / self.upm, height_scale=1.0
            )
            tags = _tags(self.fillings.get(str(opening.tag), opening))
            exterior = float(template.get("window_sign", 1.0))
            half_t = thickness * self.upm / 2.0
            for entity in entities:
                if kind == "WINDOW":
                    # the window block spans the wall from one face (y 0..1 x yscale): it starts on the face opposite its depth
                    shift = -normal * exterior * half_t
                    if (
                        entity.get("type") == "insert"
                        and entity.get("name") == "WINDOW"
                    ):
                        entity["yscale"] = exterior * thickness * self.upm
                        entity["point"] = (
                            np.asarray(entity["point"][:2], dtype=float) + shift
                        ).tolist()
                    elif entity.get("_mullion"):
                        start = np.asarray(entity["start"][:2], dtype=float) + shift
                        entity["start"] = start.tolist()
                        entity["end"] = (
                            start + normal * exterior * thickness * self.upm
                        ).tolist()
                elif kind == "DOOR" and entity.get("type") == "insert":
                    # hinge on the wall face of the swing side: the leaf opens into the room, never through the wall
                    side = float(entity.get("_swing_side") or swing)
                    entity["point"] = (
                        np.asarray(entity["point"][:2], dtype=float)
                        + normal * side * half_t
                    ).tolist()
                entity["_on_face"] = True
                entity.update(tags)
            (windows if kind == "WINDOW" else doors).extend(entities)
            self.blocks.update(
                str(e["name"]) for e in entities if e.get("type") == "insert"
            )
            drawn.add(str(opening.tag))
            self.report["openings"][str(opening.tag)] = {
                "kind": plan_opening.kind,
                "width_m": round(width, 3),
                "host": str(host.tag),
            }
        missing = sorted(set(plan_openings) - drawn)
        if missing:
            self.report["warnings"].append(
                f"openings not in the IFC (not drawn): {missing}"
            )
        self._set(DOOR_LAYER, doors)
        self._set(WINDOW_LAYER, windows)

    def _opening_template(
        self, old_entities: list[dict[str, Any]], plan_opening: Any
    ) -> dict[str, Any]:
        centre = np.asarray(plan_opening.center[:2], dtype=float)
        reach = (
            OPENING_TEMPLATE_REACH_M + float(plan_opening.wall_thickness_m or 0.0) / 2.0
        ) * self.upm
        template: dict[str, Any] = {}
        for entity in old_entities:
            marker = entity.get("_opening_center")
            if (
                marker is None
                or float(np.linalg.norm(np.asarray(marker[:2], dtype=float) - centre))
                > reach
            ):
                continue
            if entity.get("type") == "insert":
                template.update(
                    {
                        key: entity.get(key)
                        for key in ("_hinge_side", "_swing_side", "_leaf_mode")
                        if entity.get(key) is not None
                    }
                )
                template["insert"] = True
                if str(entity.get("name")) == "WINDOW":
                    template["window_sign"] = (
                        -1.0 if float(entity.get("yscale", 1.0)) < 0 else 1.0
                    )
            if entity.get("_opening_label"):
                template["label"] = True
        return template

    # ------------------------------------------------------------------------------------------------------ rooms
    def rooms(self) -> None:
        from samcloud.ortho.vector.room_names import room_label_text

        old_labels = [
            e
            for e in self.old.get(ANNO_LAYER, [])
            if e.get("type") == "text" and "_room_name" in e
        ]
        height = _median(
            [e.get("height") for e in old_labels], DEFAULT_ROOM_TEXT_M * self.upm
        )
        rotation = _median([e.get("rotation") for e in old_labels], 0.0)
        template = {
            k: v
            for k, v in (old_labels[0] if old_labels else {}).items()
            if k in ("align",)
        }
        plan_rooms = {str(r.id): r for r in getattr(self.plan, "rooms", [])}
        outlines: list[dict[str, Any]] = []
        for space in self.spaces:
            outline = _poly(
                self._to_plan(space.params.outline),
                [self._to_plan(h) for h in (space.params.holes or [])],
            )
            if outline is None:
                continue
            tag = str(space.tag)
            room_id = tag.split(".", 1)[0]
            room = plan_rooms.get(room_id)
            tags = _tags(space)
            outlines.append(
                {
                    "type": "polyline",
                    "points": _ring(outline),
                    "closed": True,
                    "holes": _holes(outline),
                    **tags,
                }
            )
            area_m2 = outline.area / (self.upm * self.upm)
            main = tag == room_id
            self.report["rooms"][tag] = {
                "name": str(space.name),
                "area_m2": round(area_m2, 2),
            }
            if not main and area_m2 < SECOND_SPACE_LABEL_M2:
                continue
            name = str(space.name or (room.name if room is not None else tag))
            point = None
            if room is not None and main and getattr(room, "label_point", None):
                candidate = Point(
                    float(room.label_point[0]), float(room.label_point[1])
                )
                if outline.buffer(-0.2 * self.upm).covers(candidate):
                    point = candidate
            if point is None:
                point = outline.representative_point()
            label = {
                **template,
                "type": "text",
                "text": room_label_text(name, area_m2),
                "point": [float(point.x), float(point.y)],
                "height": height,
                "rotation": rotation,
                "_room_name": name,
                **tags,
            }
            name_en = getattr(room, "name_en", None) if room is not None else None
            if name_en:
                label["_room_names"] = {"de": name, "en": str(name_en)}
            self.room_labels.append(label)
        self._set(AREA_LAYER, outlines)

    # -------------------------------------------------------------------------------------------------- furniture
    def furniture(self) -> None:
        furniture_layers = [
            name
            for name in self.layers
            if name in FURNITURE_LAYERS or name in self.manual_layers
        ]
        old_outlines: list[tuple[str, dict[str, Any], Polygon]] = []
        for layer in furniture_layers:
            for entity in self.old.get(layer, []):
                if (
                    entity.get("type") == "polyline"
                    and entity.get("closed")
                    and len(entity.get("points") or []) >= 3
                ):
                    shape = _poly(entity["points"])
                    if shape is not None:
                        old_outlines.append((layer, entity, shape))
        shapes = {
            fid: shape
            for fid, (element, _item) in self.items.items()
            if (shape := _poly(self._to_plan(element.params.footprint))) is not None
        }
        old_match: dict[
            str, tuple[dict[str, Any], float]
        ] = {}  # item -> (old outline, IoU)
        old_footprints: dict[str, Polygon] = {}  # item -> matched old outline shape
        for _layer, entity, shape in old_outlines:
            scores = sorted(
                ((_iou(shape, other), fid) for fid, other in shapes.items()),
                reverse=True,
            )
            if (
                scores
                and scores[0][0] >= 0.5
                and (
                    scores[0][1] not in old_match
                    or old_match[scores[0][1]][1] < scores[0][0]
                )
            ):
                old_match[scores[0][1]] = (entity, scores[0][0])
                old_footprints[scores[0][1]] = shape
        furn_id_owner = {
            entity.get("_furn_id"): fid
            for fid, (entity, _score) in old_match.items()
            if entity.get("_furn_id") is not None
        }

        kept: dict[str, list[dict[str, Any]]] = {
            layer: [] for layer in furniture_layers
        }
        from samcloud.ortho.vector.symbols import sanitary_insert

        sanitary = {fid for fid, (_, item) in self.items.items()
                    if (item.fit or {}).get("model") in ("toilet", "washbasin", "bathtub", "shower")
                    and item.facing_deg is not None and item.solids}
        symbol_owner: dict[str, str] = {}
        dropped = 0
        for layer in furniture_layers:
            for entity in self.old.get(layer, []):
                kind = entity.get("type")
                if (
                    kind == "polyline"
                    and entity.get("closed")
                    and len(entity.get("points") or []) >= 3
                ):
                    continue  # outlines are redrawn from the IFC footprints
                if kind == "text" or (
                    layer == UPPER_LAYER and kind in ("polyline", "line")
                ):
                    dropped += 1  # labels and the upper-cabinet cross are drawn new
                    continue
                owner = self._owner(entity, layer, shapes, furn_id_owner)
                if owner is None:
                    dropped += 1
                    continue
                tags = _tags(self.items[owner][0])
                if kind == "insert":
                    if owner in sanitary:
                        if owner in symbol_owner:
                            continue
                        entity = sanitary_insert(self.items[owner][1].to_dict(), entity)
                        self.blocks.add(entity["name"])
                    symbol_owner[owner] = str(entity.get("name") or "")
                    kept[layer].append(
                        {
                            **{
                                k: v for k, v in entity.items() if k not in ELEMENT_KEYS
                            },
                            **tags,
                        }
                    )
                    continue
                old_footprint = old_footprints.get(owner)
                new_footprint = shapes.get(owner)
                if not _footprint_changed(
                    old_footprint, new_footprint, FOOTPRINT_CHANGE_TOL_M * self.upm
                ):
                    kept[layer].append(
                        {
                            **{
                                k: v for k, v in entity.items() if k not in ELEMENT_KEYS
                            },
                            **tags,
                        }
                    )
                    continue
                # The item's footprint changed: fit the old detail line to the new footprint
                # instead of dropping it, so an extended run keeps its detail lines.
                if kind in ("polyline", "line") and new_footprint is not None:
                    fitted = self._fit_detail(entity, old_footprint, new_footprint)
                    if fitted is None:
                        dropped += 1
                        continue
                    kept[layer].append(
                        {
                            **{
                                k: v for k, v in fitted.items() if k not in ELEMENT_KEYS
                            },
                            **tags,
                        }
                    )
                else:
                    dropped += 1  # a non-line detail has no fitted geometry: drop it like before
        self.report["dropped"]["furniture_entities"] = dropped

        old_texts = {
            e.get("_furn_id"): e
            for e in self.old.get(ANNO_LAYER, [])
            if e.get("type") == "text" and e.get("_furn_id") is not None
        }
        text_height = _median(
            [e.get("height") for e in old_texts.values()],
            DEFAULT_FURNITURE_TEXT_M * self.upm,
        )
        rotation = _median([e.get("rotation") for e in old_texts.values()], 0.0)
        placed: list[Polygon] = [
            _text_box(
                Point(*label["point"][:2]),
                label["text"],
                float(label["height"]),
                float(label.get("rotation") or 0.0),
            )
            for label in self.room_labels
        ]
        labels: dict[str, list[dict[str, Any]]] = {}
        for fid in sorted(self.items):
            element, item = self.items[fid]
            shape = shapes.get(fid)
            if shape is None:
                continue
            layer = self._furniture_layer(item)
            kept.setdefault(layer, [])
            tags = _tags(element)
            top_m = (
                float(getattr(element.params, "z_top", self.elevation)) - self.elevation
            )
            mesh = (
                str(
                    getattr(element.params, "shape_source", "")
                    or getattr(item, "shape_source", "")
                    or ""
                )
                == "mesh"
            )
            outline = self._oriented_rectangle(shape) if mesh else shape
            if fid in sanitary and fid not in symbol_owner:
                symbol = sanitary_insert(item.to_dict())
                self.blocks.add(symbol["name"])
                kept[layer].append({**symbol, **tags})
                symbol_owner[fid] = symbol["name"]
            if fid not in symbol_owner:
                entity = {
                    "type": "polyline",
                    "points": _ring(outline),
                    "closed": True,
                    "holes": [],
                    "_label": item.label,
                    "_semantic_label": item.semantic_label,
                    **tags,
                }
                if (item.fit or {}).get("evidence") == "manual":
                    entity["_evidence"] = "manual"
                kept[layer].append(entity)
                if _names(item) & (CHAIR_KINDS | {"sofa", "couch"}):
                    for solid in item.solids:
                        if solid.get("role") == "back" and solid.get("outline"):
                            kept.setdefault(DETAIL_LAYER, []).append({
                                "type": "polyline", "points": solid["outline"], "closed": True, **tags,
                            })
                if layer == UPPER_LAYER:
                    kept[layer].extend(self._cross(outline, tags))
                if mesh and _names(item) & DISPLAY_KINDS:
                    kept[layer].extend(self._display_symbol(outline, item, tags))
            self.report["furniture"][fid] = {
                "layer": layer,
                "class": str(element.ifc_class),
                "top_m": round(top_m, 3),
                "mesh": mesh,
                "symbol": symbol_owner.get(fid),
            }
            block = symbol_owner.get(fid, "").upper()
            if block and not item.label_en and (  # label_en = a name given by the AI or the user
                str(item.layer) == "P-SANI" or block.startswith(SELF_NAMING_BLOCKS)
            ):
                continue  # sanitary blocks carry their LABEL attribute; the sink / cooktop block in the worktop names itself
            text_layer = layer if layer in LABEL_ON_OWN_LAYER else ANNO_LAYER
            text = furniture_label_text(item, top_m)
            point, box, turn = self._label_point(
                fid, shape, text, old_texts, old_match, placed, text_height, rotation
            )
            placed.append(box)
            labels.setdefault(text_layer, []).append(
                {
                    "type": "text",
                    "text": text,
                    "point": [float(point.x), float(point.y)],
                    "height": text_height,
                    "rotation": turn,
                    "_furn_label": True,
                    **names_entry(_label_name(item), getattr(item, "label_en", None)),
                    **tags,
                }
            )
        skipped = sorted(set(self.plan_furniture) - set(self.items))
        if skipped:
            self.report["warnings"].append(
                f"furniture not in the IFC (not drawn): {skipped}"
            )
        for layer, entities in kept.items():
            self._set(layer, entities + labels.pop(layer, []))
        # A-ANNO: foreign texts stay; room and furniture labels are replaced
        old_shapes = [shape for _layer, _entity, shape in old_outlines]
        anno = []
        for entity in self.old.get(ANNO_LAYER, []):
            if entity.get("type") == "text":
                if (
                    "_room_name" in entity
                    or entity.get("_furn_id") is not None
                    or entity.get("_furn_label")
                    or entity.get("_element_id")
                ):
                    continue
                if entity.get("_assistant_edit") and not entity.get("_opening_label"):
                    continue
                point = entity.get("point")
                if point is not None and any(
                    s.buffer(OWNER_REACH_M * self.upm).covers(
                        Point(float(point[0]), float(point[1]))
                    )
                    for s in old_shapes
                ):
                    continue
            anno.append(entity)
        self._set(ANNO_LAYER, anno + self.room_labels + labels.pop(ANNO_LAYER, []))
        for layer, entities in labels.items():
            self.layers.setdefault(layer, []).extend(entities)
            self.touched.add(layer)

    def _assistant_layers(self) -> set[str]:
        try:
            from samcloud.assistant.dxf_patch import assistant_layer_styles

            return set(assistant_layer_styles())
        except Exception:  # noqa: BLE001 - the assistant package is optional here
            return {"A-FURN-MANUAL"}

    def _furniture_layer(self, item: Any) -> str:
        layer = str(item.layer or "A-FURN")
        return (
            layer if layer in self.layers or layer in self.manual_layers else "A-FURN"
        )

    def _owner(
        self,
        entity: dict[str, Any],
        layer: str,
        shapes: dict[str, Polygon],
        furn_id_owner: dict[Any, str],
    ) -> str | None:
        """The item an old non-outline entity belongs to (None = orphan): catalogue blocks by kind and position, the rest by
        ``_furn_id`` or by lying inside one footprint of the same layer (detail lines: any furniture layer)."""
        if (
            entity.get("_furn_id") is not None
            and entity.get("_furn_id") in furn_id_owner
        ):
            return furn_id_owner[entity["_furn_id"]]
        candidates = {
            fid: shape
            for fid, shape in shapes.items()
            if layer == DETAIL_LAYER
            or self._furniture_layer(self.items[fid][1]) == layer
        }
        if entity.get("type") == "insert" and entity.get("point") is not None:
            name = str(entity.get("name") or "").upper()
            point = Point(float(entity["point"][0]), float(entity["point"][1]))
            kinded = [
                (shape.distance(point), fid)
                for fid, shape in candidates.items()
                if self.items[fid][1].catalogue_kind
                and name.startswith(str(self.items[fid][1].catalogue_kind).upper())
            ]
            kinded = [hit for hit in kinded if hit[0] <= INSERT_KIND_REACH_M * self.upm]
            if kinded:
                return min(kinded)[1]
            hits = [
                (shape.area, fid)
                for fid, shape in candidates.items()
                if shape.buffer(INSERT_REACH_M * self.upm).covers(point)
            ]
            return min(hits)[1] if hits else None
        points = _entity_points(entity)
        if not points:
            return None
        reach = OWNER_REACH_M * self.upm
        hits = [
            (shape.area, fid)
            for fid, shape in candidates.items()
            if all(shape.buffer(reach).covers(Point(*p)) for p in points)
        ]
        return min(hits)[1] if hits else None

    def _fit_detail(
        self,
        entity: dict[str, Any],
        old_footprint: Polygon | None,
        new_footprint: Polygon,
    ) -> dict[str, Any] | None:
        """Old detail line fitted to the new footprint; None when nothing of it survives.

        Open line ends that sit on the old footprint edge are extended along their own direction to the new edge, then the
        line is clipped to the new footprint and the longest piece kept.  Without an old outline the ends are only extended
        while the outward ray still stays on the new footprint, so a line already ending at the edge is unchanged.  The
        footprint is padded by ``DETAIL_FIT_EPS_M`` because kitchen detail lines are drawn exactly on the outline edge."""
        from shapely.geometry import LineString

        coords = _line_coords(entity)
        if coords is None or len(coords) < 2:
            return None
        closed = bool(entity.get("closed")) or (
            len(coords) >= 3 and coords[0] == coords[-1]
        )
        padding = DETAIL_FIT_EPS_M * self.upm
        try:
            array = [np.asarray(point, dtype=float) for point in coords]
            if not closed:
                tolerance = DETAIL_EDGE_TOL_M * self.upm
                if old_footprint is not None:
                    first_flag = (
                        old_footprint.boundary.distance(Point(*array[0])) <= tolerance
                    )
                    last_flag = (
                        old_footprint.boundary.distance(Point(*array[-1])) <= tolerance
                    )
                    require_inside = False
                else:
                    first_flag = last_flag = True
                    require_inside = True
                if first_flag:
                    extended = _extend_to_boundary(
                        array[0], array[1], new_footprint, require_inside, padding
                    )
                    if extended is not None:
                        array[0] = np.asarray(extended, dtype=float)
                if last_flag:
                    extended = _extend_to_boundary(
                        array[-1], array[-2], new_footprint, require_inside, padding
                    )
                    if extended is not None:
                        array[-1] = np.asarray(extended, dtype=float)
            line = LineString([(float(p[0]), float(p[1])) for p in array])
            clipped = line.intersection(new_footprint.buffer(padding))
        except Exception:  # noqa: BLE001 - degenerate geometry yields no fitted line
            return None
        pieces = _lines(clipped)
        if not pieces:
            return None
        best = max(pieces, key=lambda piece: piece.length)
        fitted = [[float(x), float(y)] for x, y in best.coords]
        if len(fitted) < 2:
            return None
        result = dict(entity)
        if entity.get("type") == "line":
            result["start"] = fitted[0]
            result["end"] = fitted[-1]
            if "points" in result:
                result["points"] = fitted
        else:
            result["points"] = fitted
        return result

    def _oriented_rectangle(self, shape: Polygon) -> Polygon:
        """Oriented bounding rectangle of a mesh footprint, at least ``MESH_MIN_DEPTH_M`` deep."""
        rectangle = shape.minimum_rotated_rectangle
        minimum = MESH_MIN_DEPTH_M * self.upm
        if (
            not isinstance(rectangle, Polygon)
            or rectangle.is_empty
            or len(rectangle.exterior.coords) < 5
        ):
            return shape.buffer(
                minimum / 2.0, cap_style=3, join_style=2
            ).minimum_rotated_rectangle
        corners = np.asarray(rectangle.exterior.coords, dtype=float)[:4]
        e1, e2 = corners[1] - corners[0], corners[2] - corners[1]
        n1, n2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
        if min(n1, n2) >= minimum:
            return rectangle
        long_edge = e1 if n1 >= n2 else e2
        direction = long_edge / max(float(np.linalg.norm(long_edge)), 1e-12)
        across = np.asarray((-direction[1], direction[0])) * minimum / 2.0
        centre, half = corners.mean(axis=0), long_edge / 2.0
        return Polygon(
            [
                tuple(centre - half - across),
                tuple(centre + half - across),
                tuple(centre + half + across),
                tuple(centre - half + across),
            ]
        )

    def _cross(self, outline: Polygon, tags: dict[str, Any]) -> list[dict[str, Any]]:
        rectangle = (
            outline
            if len(outline.exterior.coords) == 5
            else outline.minimum_rotated_rectangle
        )
        corners = [
            [float(c[0]), float(c[1])] for c in list(rectangle.exterior.coords)[:4]
        ]
        if len(corners) < 4:
            return []
        return [
            {
                "type": "polyline",
                "points": [corners[0], corners[2]],
                "closed": False,
                "_upper_cross": True,
                **tags,
            },
            {
                "type": "polyline",
                "points": [corners[1], corners[3]],
                "closed": False,
                "_upper_cross": True,
                **tags,
            },
        ]

    def _display_symbol(
        self, rectangle: Polygon, item: Any, tags: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Screen symbol of a display: a line along the long side, a third of the depth inside the screen face (the side the
        item faces when known, else the middle line)."""
        corners = np.asarray(rectangle.exterior.coords, dtype=float)[:4]
        if len(corners) < 4:
            return []
        e1, e2 = corners[1] - corners[0], corners[2] - corners[1]
        if np.linalg.norm(e1) >= np.linalg.norm(e2):
            long_edge, across, origin = e1, e2, corners[0]
        else:
            long_edge, across, origin = e2, -e1, corners[1]
        depth = float(np.linalg.norm(across))
        if depth <= 0:
            return []
        inward = across / depth
        fraction = 0.5
        if getattr(item, "facing_deg", None) is not None:
            facing = math.radians(float(item.facing_deg))
            front = np.asarray((math.cos(facing), math.sin(facing)))
            fraction = 2.0 / 3.0 if float(np.dot(front, inward)) > 0 else 1.0 / 3.0
        start = origin + inward * depth * fraction
        return [
            {
                "type": "polyline",
                "points": [start.tolist(), (start + long_edge).tolist()],
                "closed": False,
                "_display_screen": True,
                **tags,
            }
        ]

    def _label_point(
        self,
        fid: str,
        shape: Polygon,
        text: str,
        old_texts: dict[Any, dict[str, Any]],
        old_match: dict[str, tuple[dict[str, Any], float]],
        placed: list[Polygon],
        height: float,
        rotation: float,
    ) -> tuple[Point, Polygon, float]:
        """Label anchor of an item (middle centre), its text box and rotation: the old collision-free place (and rotation) when
        it still lies at the item, else the pole of inaccessibility, along the long side of a narrow item the text does not
        fit across; moved in line steps until the box overlaps no placed label."""
        candidates: list[tuple[Point, float]] = []
        old = old_match.get(fid)
        if old is not None and old[0].get("_furn_id") in old_texts:
            previous = old_texts[old[0]["_furn_id"]]
            candidate = Point(float(previous["point"][0]), float(previous["point"][1]))
            if shape.buffer(LABEL_KEEP_REACH_M * self.upm).covers(candidate):
                candidates.append((candidate, float(previous.get("rotation") or 0.0)))
        angle = rotation
        rectangle = shape.minimum_rotated_rectangle
        if isinstance(rectangle, Polygon) and len(rectangle.exterior.coords) >= 5:
            corners = np.asarray(rectangle.exterior.coords, dtype=float)[:3]
            e1, e2 = corners[1] - corners[0], corners[2] - corners[1]
            long_edge, short = (
                (e1, float(np.linalg.norm(e2)))
                if np.linalg.norm(e1) >= np.linalg.norm(e2)
                else (e2, float(np.linalg.norm(e1)))
            )
            long_angle = _readable(math.degrees(math.atan2(long_edge[1], long_edge[0])))
            across = (
                abs(_readable(long_angle - rotation)) > 45.0
            )  # the item runs across the plan's text direction
            if across and _text_width(text, height) > short:
                angle = long_angle
        point = shape.representative_point()
        try:
            from shapely import polylabel

            inside = polylabel(shape, tolerance=0.01 * self.upm)
            if shape.covers(inside):
                point = inside
        except Exception:  # noqa: BLE001 - the representative point is fine
            pass
        candidates.append((point, angle))
        step = 1.3 * height
        first: tuple[Point, Polygon, float] | None = None
        for base, turn in candidates:
            normal = (-math.sin(math.radians(turn)), math.cos(math.radians(turn)))
            for offset in (0.0, -1, 1, -2, 2, -3, 3, -4, 4):
                anchor = Point(
                    base.x + normal[0] * float(offset) * step,
                    base.y + normal[1] * float(offset) * step,
                )
                box = _text_box(anchor, text, height, turn)
                if first is None:
                    first = (anchor, box, turn)
                if not any(box.intersects(other) for other in placed):
                    return anchor, box, turn
        assert first is not None
        return first

    # ------------------------------------------------------------------------------------------------------ finish
    def finish(self) -> Any:
        from samcloud.dxf.result import LayerStatus

        statuses = dict(self.result.statuses)
        for name in self.touched:
            count = len(self.layers.get(name, []))
            old = statuses.get(name)
            statuses[name] = LayerStatus(
                name,
                "ok" if count else "empty",
                (old.reason if old is not None and count else None)
                if count
                else "no geometry survived filtering",
                count,
            )
        colors, linetypes = (
            dict(self.result.layer_colors),
            dict(self.result.layer_linetypes),
        )
        hatches, styles = (
            dict(self.result.layer_hatches),
            {k: dict(v) for k, v in self.result.layer_styles.items()},
        )
        try:
            from samcloud.assistant.dxf_patch import assistant_layer_styles

            manual = assistant_layer_styles()
        except Exception:  # noqa: BLE001
            manual = {}
        if self.layers.get(OVERHEAD_LAYER) and OVERHEAD_LAYER not in colors:
            colors[OVERHEAD_LAYER] = int(OVERHEAD_STYLE["color"])
            linetypes.setdefault(OVERHEAD_LAYER, str(OVERHEAD_STYLE["linetype"]))
            hatches.setdefault(OVERHEAD_LAYER, False)
            styles.setdefault(OVERHEAD_LAYER, {})["lineweight"] = int(
                OVERHEAD_STYLE["lineweight"]
            )
        for name in self.layers:
            style = manual.get(name)
            if style is None or name in colors:
                continue
            colors[name] = int(style.get("color", 7))
            linetypes.setdefault(name, str(style.get("linetype", "CONTINUOUS")))
            hatches.setdefault(name, False)
            if style.get("lineweight") is not None:
                styles.setdefault(name, {})["lineweight"] = int(style["lineweight"])
        layers = {
            name: entities
            for name, entities in self.layers.items()
            if entities or name in self.result.layers
        }
        return replace(
            self.result,
            layers=layers,
            statuses=statuses,
            layer_colors=colors,
            layer_linetypes=linetypes,
            layer_hatches=hatches,
            layer_styles=styles,
            blocks=sorted(self.blocks),
        )


# ---------------------------------------------------------------------------------------------------------------- API
def sync_result_with_plan(
    result: Any, plan: Any, scene: Any | None = None
) -> tuple[Any, dict[str, Any]]:
    """``result`` (indoor DxfPlanResult in the plan frame) with walls, openings, rooms and furniture drawn from the IFC
    scene of ``plan``; returns (new result, report).  ``scene`` defaults to ``build_scene(plan)`` like the IFC export."""
    scene = scene if scene is not None else build_level_scene(plan)
    sync = _Sync(result, plan, scene)
    sync.walls_and_hatch()
    sync.openings_symbols()
    sync.rooms()
    sync.furniture()
    report = sync.report
    report["counts"] = {
        "plan_walls": len(getattr(plan, "walls", [])),
        "ifc_walls": len(sync.walls),
        "dxf_wall_elements": len(
            {
                e.get("_element_id")
                for layer in (WALL_LAYER, OVERHEAD_LAYER)
                for e in sync.layers.get(layer, [])
            }
        ),
        "openings": len(report["openings"]),
        "spaces": len(report["rooms"]),
        "furniture": len(report["furniture"]),
    }
    from samcloud.dxf.stair_symbols import redraw

    return redraw(sync.finish(), plan), report


_SCENE_CACHE: dict[str, tuple[tuple[Any, ...], Any, Any]] = {}


def _scene_config_path() -> Path:
    try:
        from samcloud.core.paths import CONFIG_DIRECTORY

        return Path(CONFIG_DIRECTORY) / "bim_scene.yaml"
    except Exception:  # noqa: BLE001
        return Path("config/bim_scene.yaml")


def _signature(path: Path) -> tuple[Any, ...]:
    parts: list[Any] = []
    for candidate in (path, _scene_config_path()):
        try:
            stat = candidate.stat()
            parts.extend([str(candidate), stat.st_mtime_ns, stat.st_size])
        except OSError:
            parts.extend([str(candidate), 0, 0])
    return tuple(parts)


def plan_and_scene(plan_file: Path | str) -> tuple[Any, Any] | None:
    """(plan, IFC scene) of a ``plan_model.json`` (cached by file stat), None when there is none."""
    path = Path(plan_file)
    if not path.is_file():
        return None
    signature = _signature(path)
    cached = _SCENE_CACHE.get(str(path))
    if cached is not None and cached[0] == signature:
        return cached[1], cached[2]
    from samcloud.bim.plan_model import load_plan_model

    plan = load_plan_model(path)
    scene = build_level_scene(plan)
    if len(_SCENE_CACHE) >= 4:
        _SCENE_CACHE.clear()
    _SCENE_CACHE[str(path)] = (signature, plan, scene)
    return plan, scene


def sync_enabled() -> bool:
    """``plan_sync.enabled`` of config/dxf_export.yaml (default on)."""
    try:
        from samcloud.dxf.config import load_dxf_config

        section = getattr(load_dxf_config(), "plan_sync", None)
        return bool(getattr(section, "enabled", True)) if section is not None else True
    except Exception:  # noqa: BLE001 - a broken config keeps the default
        return True


def plan_synced_result(
    result: Any, cache_dir: Path | str, logger: logging.Logger | None = None
) -> tuple[Any, dict[str, Any] | None]:
    """The indoor ortho result redrawn from ``plan_model.json`` beside it (``cache_dir``); never raises.

    Unchanged (report None) for outdoor results, without a plan model or with ``plan_sync.enabled: false``; on an error the
    cached drawing is returned with a warning (the export never fails because of the sync)."""
    log = logger or LOGGER
    if getattr(result, "mode", None) != "indoor" or not sync_enabled():
        return result, None
    try:
        loaded = plan_and_scene(Path(cache_dir) / "plan_model.json")
        if loaded is None:
            return result, None
        plan, scene = loaded
        return sync_result_with_plan(result, plan, scene)
    except Exception as error:  # noqa: BLE001 - the cached drawing is still a valid plan
        log.warning(
            f"DXF plan sync failed, the cached drawing is exported: {type(error).__name__}: {error}"
        )
        return result, {"error": f"{type(error).__name__}: {error}"}


def sync_summary(report: dict[str, Any], level: str | None = None) -> dict[str, Any]:
    """Compact form of a sync report for last_export.json and the log."""
    if report.get("error"):
        return {"level": level, "error": report["error"]}
    return {
        "level": level,
        **dict(report.get("counts") or {}),
        "warnings": list(report.get("warnings") or [])[:10],
        "dropped": dict(report.get("dropped") or {}),
    }


# --------------------------------------------------------------------------------------------------------- checking
def element_index(result: Any) -> dict[str, dict[str, Any]]:
    """{element id: {"layers", "outlines" (closed outlines), "fills" (hatches), "texts", "ifc_class"}} of a synced result (plan units)."""
    index: dict[str, dict[str, Any]] = {}
    for layer, entities in result.layers.items():
        for entity in entities:
            element_id = entity.get("_element_id")
            if not element_id:
                continue
            record = index.setdefault(
                str(element_id),
                {
                    "layers": set(),
                    "outlines": [],
                    "fills": [],
                    "texts": [],
                    "ifc_class": entity.get("_ifc_class"),
                },
            )
            record["layers"].add(layer)
            closed_outline = entity.get("type") == "polyline" and entity.get("closed")
            if (closed_outline or entity.get("type") == "hatch") and len(
                entity.get("points") or []
            ) >= 3:
                shape = _poly(entity["points"], entity.get("holes"))
                if shape is not None:
                    (
                        record["fills"]
                        if entity.get("type") == "hatch"
                        else record["outlines"]
                    ).append(shape)
            elif entity.get("type") == "text":
                record["texts"].append(str(entity.get("text") or ""))
    return index


def dxf_ifc_differences(
    result: Any,
    scene: Any,
    units_per_metre: float = 1.0,
    *,
    iou_min: float = 0.9,
    height_tol_m: float = 0.05,
) -> dict[str, Any]:
    """Element-by-element comparison of a DXF result with the IFC scene (by ``_element_id`` = IFC tag).

    Returns {"checked", "missing_in_dxf", "missing_in_ifc", "geometry" [(id, IoU)], "height" [(id, dxf h, IFC top)]}: walls
    (IFC footprint minus the opening voids) and spaces by the IoU of the drawn outlines, furniture by its label "h=" against
    the IFC body top above the storey floor."""
    import re

    from samcloud.bim.core.model import (
        FurnitureElement,
        OpeningElement,
        SpaceElement,
        WallElement,
    )

    upm = float(units_per_metre or 1.0)
    index = element_index(result)
    storeys = list(scene.storeys.values())
    elevation = float(storeys[0].elevation) if storeys else 0.0
    geometries = _wall_geometries(scene)
    by_id = {e.id: e for e in scene.elements.values()}
    voids: dict[str, list[Polygon]] = {}
    for element in scene.elements.values():
        if isinstance(element, OpeningElement):
            found = opening_void(element, by_id, geometries, upm)
            if found is not None:
                voids.setdefault(found[5].id, []).append(found[0])
    expected: dict[str, tuple[Any, Polygon | None]] = {}
    for element in scene.elements.values():
        tag = str(element.tag or "")
        if not tag:
            continue
        if isinstance(element, WallElement):
            geometry = geometries.get(element.id)
            standing = None if geometry is None else _standing(geometry)
            body = None if standing is None else scale(standing, upm, upm, origin=(0.0, 0.0))
            if body is not None and voids.get(element.id):
                body = body.difference(unary_union(voids[element.id]))
            expected[tag] = (element, body)
        elif isinstance(element, SpaceElement):
            expected[tag] = (
                element,
                _poly([[x * upm, y * upm] for x, y in element.params.outline]),
            )
        elif (
            isinstance(element, FurnitureElement)
            and getattr(element.params, "layer", None) != "A-CLNG-OBJ"
            and not str(tag).startswith("C")
        ):
            expected[tag] = (
                element,
                _poly([[x * upm, y * upm] for x, y in element.params.footprint]),
            )
        elif isinstance(element, OpeningElement):
            expected[tag] = (element, None)
    report: dict[str, Any] = {
        "checked": 0,
        "missing_in_dxf": [],
        "missing_in_ifc": [],
        "geometry": [],
        "height": [],
    }
    for tag, (element, shape) in sorted(expected.items()):
        record = index.get(tag)
        if record is None:
            report["missing_in_dxf"].append(tag)
            continue
        report["checked"] += 1
        drawn_shapes = (
            record["fills"]
            if isinstance(element, WallElement) and record["fills"]
            else record["outlines"]
        )
        if (
            isinstance(element, (WallElement, SpaceElement))
            and shape is not None
            and not shape.is_empty
            and drawn_shapes
        ):
            drawn = unary_union(drawn_shapes)
            score = _iou(shape, drawn)
            if score < iou_min:
                report["geometry"].append((tag, round(score, 3)))
        if isinstance(element, FurnitureElement):
            top = float(element.params.z_top) - elevation
            for text in record["texts"]:
                match = re.search(r"h=(-?\d+(?:\.\d+)?)", text)
                if match and abs(float(match.group(1)) - top) > height_tol_m:
                    report["height"].append((tag, float(match.group(1)), round(top, 3)))
    known = set(expected) | {
        str(e.tag) for e in scene.elements.values() if getattr(e, "tag", None)
    }
    report["missing_in_ifc"] = sorted(tag for tag in index if tag not in known)
    return report
