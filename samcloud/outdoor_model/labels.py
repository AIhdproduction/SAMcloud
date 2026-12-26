# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Plan labels of the outdoor DXF: buildings, pavement areas, site walls, fences and curbs.

The labels follow the usual survey-plan conventions:

* building: ``Gebäude <n>`` and ``First <z>  Traufe <z>`` (or ``Dach <z>`` for a flat roof), absolute LN02 heights,
  inside the footprint and turned along the building's main axis;
* pavement area: ``Strasse`` / ``Trottoir`` / ``Weg`` inside the area, turned along its main direction (large areas get
  one label per ``area_label_spacing_m`` cell);
* site wall / fence: ``Mauer h=<m>`` / ``Zaun h=<m>`` beside the line, turned along it;
* curb: ``Randstein h=<reveal>`` beside the line on the side away from the road, only where the reveal was measured.

Trees and manholes are labelled by their block attributes (``samcloud.dxf.writer``). The values are the ones the IFC
writes (``samcloud.bim.core.ifc.outdoor_props``), so DXF and IFC agree, and the label text is also stored on the element
as the IFC property ``Beschriftung``. Texts are baked in German and translated to the app language at export by
``samcloud.dxf.text_language`` (tables in ``app/locales/<lang>/dxf_labels.json``). Labels never overlap each other or
the tree / manhole symbols: a label that cannot be placed free is moved along its object or shrunk; a wall / fence label
that still finds no free place (or a piece shorter than ``min_line_length_m``) gets the short text ``h=<m>`` (every
element is labelled), placed as the last resort even where it touches another label.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polylabel

from samcloud.drone.contracts import LocalFrame
from samcloud.dxf.text_language import names_entry

LOGGER = logging.getLogger(__name__)

LABEL_LAYERS: dict[str, str] = {
    "building": "S-BLDG-TEXT",
    "pavement": "S-PAVE-TEXT",
    "site_wall": "S-WALL-TEXT",
    "fence": "S-FENC-TEXT",
    "curb": "S-CURB-TEXT",
}
NAME_LAYER = "S-SITE-FURN-TEXT"  # given names of the other kinds (trees, manholes, stairs, ...)
#: German display names (the IFC ObjectType words); the DXF export translates them.
PAVEMENT_NAMES: dict[str, str] = {"road": "Strasse", "sidewalk": "Trottoir", "path": "Weg"}
BUILDING_TEXT = "Gebäude {number}"
GREEN_ROOF_TEXT = "Gründach"   # Third building line on a green roof (DXF language table: names.green_roof)
ROOF_RIDGE_TEXT = "First {ridge}  Traufe {eave}"
ROOF_FLAT_TEXT = "Dach {height}"
HEIGHT_TEXT = "{name} h={height}"
SHORT_HEIGHT_TEXT = "h={height}"  # Short pieces / crowded places (the layer names the kind)
NAMES: dict[str, str] = {"site_wall": "Mauer", "fence": "Zaun", "curb": "Randstein",
                         "site_wall_view": "Mauer (Ansicht)"}  # one side seen: the thickness is not measured

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "building_text_height_m": 0.8,
    "area_text_height_m": 0.6,
    "line_text_height_m": 0.3,
    "min_text_height_m": 0.2,
    "min_area_m2": 5.0,                # smaller pavement areas get no type label
    "area_label_spacing_m": 40.0,      # large areas: one label per cell of this size
    "min_line_length_m": 1.0,          # shorter walls / fences get no label
    "reuse_label_m": 1.5,              # a wall / fence with the same label text this close already has its label
    "min_curb_length_m": 3.0,          # shorter curbs get no label
    "flat_roof_tolerance_m": 0.25,     # ridge - eave below this: one "Dach" height
    "char_width": 0.72,                # text width per character, in text heights (box estimate)
    "ifc_property": True,              # also store the label text as the IFC property "Beschriftung"
}


def label_settings(config: dict | None) -> dict[str, Any]:
    """``dxf.labels`` merged over :data:`DEFAULTS` (read defensively: the config may lack the section)."""
    raw = ((config or {}).get("dxf") or {}).get("labels")
    cfg = dict(DEFAULTS)
    if isinstance(raw, dict):
        cfg.update({k: v for k, v in raw.items() if v is not None})
    elif isinstance(raw, bool):
        cfg["enabled"] = raw
    return cfg


def readable_angle(degrees: float) -> float:
    """Text rotation in (-90, 90]: the text never reads upside down."""
    a = (float(degrees) + 180.0) % 360.0 - 180.0
    if a > 90.0:
        a -= 180.0
    elif a <= -90.0:
        a += 180.0
    return a


def text_box(xy, text: str, height: float, rotation: float, char_width: float = DEFAULTS["char_width"]) -> Polygon:
    """Rotated rectangle of a MIDDLE_CENTER text (width estimated from the character count)."""
    w = max(len(text), 1) * char_width * height / 2.0
    h = height / 2.0
    c, s = math.cos(math.radians(rotation)), math.sin(math.radians(rotation))
    corners = [(-w, -h), (w, -h), (w, h), (-w, h)]
    return Polygon([(xy[0] + x * c - y * s, xy[1] + x * s + y * c) for x, y in corners])


def _main_angle(geom) -> float:
    """Direction (degrees) of the long side of the minimum rotated rectangle."""
    rect = geom.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return 0.0
    pts = np.asarray(rect.exterior.coords)[:4]
    edges = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    longest = edges[int(np.argmax(np.hypot(edges[:, 0], edges[:, 1])))]
    return math.degrees(math.atan2(longest[1], longest[0]))


def _fmt(value: float) -> str:
    return f"{float(value):.2f}"


@dataclass
class _Placer:
    """Placed label boxes and fixed obstacles (local frame)."""

    boxes: list[Polygon] = field(default_factory=list)

    def free(self, geom: Polygon) -> bool:
        return not any(geom.intersects(other) for other in self.boxes)

    def add(self, geom: Polygon) -> None:
        self.boxes.append(geom)


def _text_entity(frame: LocalFrame, xy, z: float, text: str, height: float, rotation: float) -> dict:
    point = frame.to_lv95(np.array([float(xy[0]), float(xy[1]), float(z)]))
    return {"type": "text", "text": text, "point": [float(v) for v in point], "height": float(height),
            "rotation": float(rotation), "align": "MIDDLE_CENTER"}


def _obstacles_from_entities(entities: dict | None, frame: LocalFrame) -> list[Polygon]:
    """Boxes of the tree / manhole symbols and their visible attribute labels (entities are in LV95)."""
    out: list[Polygon] = []
    origin = np.asarray(frame.origin_lv95, dtype=float)
    for groups in (entities or {}).values():
        for layer_entities in (groups or {}).values():
            for entity in layer_entities or ():
                if entity.get("type") != "insert":
                    continue
                x, y = float(entity["point"][0]) - origin[0], float(entity["point"][1]) - origin[1]
                r = max(float(entity.get("label_offset") or 0.0), 0.3 * abs(float(entity.get("xscale", 1.0))))
                out.append(Point(x, y).buffer(max(r, 0.2), 8))
                tags = entity.get("visible_tags") or ()
                if tags:
                    h = float(entity.get("text_height") or 0.2)
                    n = len(tags)
                    out.append(box(x + r, y - 0.75 * h * n, x + r + 0.5 * h + 14 * 0.72 * h, y + 0.75 * h * n))
    return out


def _line_label(placer: _Placer, axis_xy: np.ndarray, text: str, height: float, min_height: float, char_width: float,
                prefer_side: int = 0, clearance: float = 0.0) -> tuple[tuple[float, float], float, float] | None:
    """Position, rotation and height of a label beside a polyline, or None when no free place is found."""
    line = LineString(axis_xy)
    if line.length <= 1e-6:
        return None
    sides = (prefer_side, -prefer_side) if prefer_side else (1, -1)
    h = height
    while h >= min_height - 1e-9:
        for t in (0.5, 0.35, 0.65, 0.2, 0.8):
            s = t * line.length
            p0 = np.asarray(line.interpolate(max(s - 0.2, 0.0)).coords[0])
            p1 = np.asarray(line.interpolate(min(s + 0.2, line.length)).coords[0])
            d = p1 - p0
            n = float(np.hypot(*d))
            if n <= 1e-9:
                continue
            d /= n
            normal = np.array([-d[1], d[0]])
            mid = np.asarray(line.interpolate(s).coords[0])
            angle = readable_angle(math.degrees(math.atan2(d[1], d[0])))
            half_len = max(len(text), 1) * char_width * h / 2.0
            if half_len * 2.0 > max(line.length * 1.5, line.length + 1.2):
                continue   # text much longer than its object: misleading (short pieces may overhang 0.6 m per end)
            for side in sides:
                xy = mid + side * normal * (clearance + 0.65 * h)
                geom = text_box(xy, text, h, angle, char_width)
                if geom.distance(line) < 0.05 * h:
                    continue
                if placer.free(geom):
                    placer.add(geom)
                    return (float(xy[0]), float(xy[1])), angle, h
        h *= 0.8
    return None


def _forced_line_label(placer: _Placer, axis_xy: np.ndarray, text: str, height: float, char_width: float,
                       clearance: float = 0.0) -> tuple[tuple[float, float], float, float] | None:
    """Last resort of a wall / fence label (every element labelled): beside the middle of the line at ``height``, even
    where it touches another label."""
    line = LineString(axis_xy)
    if line.length <= 1e-6:
        point = np.asarray(axis_xy[0], float)
        geom = text_box(point + (0.0, clearance + 0.65 * height), text, height, 0.0, char_width)
        placer.add(geom)
        return (float(point[0]), float(point[1] + clearance + 0.65 * height)), 0.0, height
    s = 0.5 * line.length
    p0 = np.asarray(line.interpolate(max(s - 0.2, 0.0)).coords[0])
    p1 = np.asarray(line.interpolate(min(s + 0.2, line.length)).coords[0])
    d = p1 - p0
    n = float(np.hypot(*d))
    d = d / n if n > 1e-9 else np.array([1.0, 0.0])
    normal = np.array([-d[1], d[0]])
    mid = np.asarray(line.interpolate(s).coords[0])
    angle = readable_angle(math.degrees(math.atan2(d[1], d[0])))
    xy = mid + normal * (clearance + 0.65 * height)
    placer.add(text_box(xy, text, height, angle, char_width))
    return (float(xy[0]), float(xy[1])), angle, height


def _area_label(placer: _Placer, region: Polygon, text: str, height: float, min_height: float, char_width: float,
                angle: float | None = None) -> tuple[tuple[float, float], float, float] | None:
    """Position, rotation and height of a label inside ``region`` (pole of inaccessibility), or None."""
    if region.is_empty or region.area <= 1e-6:
        return None
    try:
        anchor = polylabel(region, tolerance=0.1)
    except Exception:  # noqa: BLE001 - degenerate polygon: use a point inside
        anchor = region.representative_point()
    rot = readable_angle(_main_angle(region) if angle is None else angle)
    inner = region.buffer(0.05)
    h = height
    while h >= min_height - 1e-9:
        for a in (rot, readable_angle(rot + 90.0), 0.0):
            geom = text_box((anchor.x, anchor.y), text, h, a, char_width)
            if inner.contains(geom) and placer.free(geom):
                placer.add(geom)
                return (anchor.x, anchor.y), a, h
        h *= 0.8
    return None


def _building_number(element) -> str:
    name = str(getattr(element, "name", "") or getattr(element, "id", ""))
    found = re.findall(r"\d+", name) or re.findall(r"\d+", str(getattr(element, "id", "")))
    return found[-1] if found else name


def own_names(element) -> tuple[str, str] | None:
    """(German, English) name given to the element (IFC properties ``NameDE`` / ``NameEN``), None without one."""
    names = [getattr((getattr(element, "properties", None) or {}).get(key), "value", None) for key in ("NameDE", "NameEN")]
    return (str(names[0]), str(names[1])) if all(names) else None


def _points_of(element) -> np.ndarray:
    """(n, 3) points of an element in the local frame: trunk, cover, axis, outline or mesh."""
    p = element.params
    if getattr(p, "trunk_xy", None) is not None:
        return np.asarray([[*p.trunk_xy[:2], p.base_z]], dtype=float)
    points = next(value for name in ("center", "axis", "points", "footprint", "outline", "vertices")
                  if (value := getattr(p, name, None)) is not None and len(value))
    points = np.atleast_2d(np.asarray(points, dtype=float))
    z = next((float(value) for name in ("z_top", "base_z", "z_bottom", "to_z") if (value := getattr(p, name, None)) is not None), 0.0)
    return points if points.shape[1] >= 3 else np.column_stack((points[:, :2], np.full(len(points), z)))


def _set_ifc_label(element, text: str, enabled: bool) -> None:
    if not enabled:
        return
    try:
        from samcloud.bim.core.model.elements import PropertyValue
        from samcloud.bim.core.model.enums import ParamOrigin
        element.properties["Beschriftung"] = PropertyValue(value=text, value_type="text", origin=ParamOrigin.FITTED)
    except Exception as exc:  # noqa: BLE001 - the label stays in the DXF
        LOGGER.debug("IFC label property skipped for %s: %s", getattr(element, "id", "?"), exc)


def label_entities(elements: Iterable, frame: LocalFrame, *, config: dict | None = None, entities: dict | None = None,
                   report: dict | None = None, scene_elements: dict | None = None) -> dict[str, list[dict]]:
    """``{layer: [text entity]}`` (LV95) labelling the buildings, pavement areas, site walls, fences and curbs of a scene.

    ``entities`` are the other builders' entities ``{builder: {layer: [entity]}}``; their tree / manhole symbols are
    kept free. ``report`` receives the count per category and the objects that could not be labelled.
    ``scene_elements`` ({id: element} of the scene that becomes the IFC) receive the label as property ``Beschriftung``
    (default: the labelled elements themselves).
    """
    cfg = label_settings(config)
    out: dict[str, list[dict]] = {}
    stats: dict[str, Any] = {"placed": {}, "skipped": {}}
    if report is not None:
        report.update(stats)
    if not cfg.get("enabled", True):
        return out
    from samcloud.bim.core.ifc.outdoor_props import building_props, curb_props, fence_props, site_wall_props
    from samcloud.bim.core.model import BuildingElement, CurbElement, FenceElement, FurnitureElement, PavementElement, SiteWallElement
    from samcloud.outdoor_model.buildings import _ring_from_mesh
    from samcloud.outdoor_model.pavement import element_footprint

    offset = tuple(float(v) for v in frame.origin_lv95)
    placer = _Placer(_obstacles_from_entities(entities, frame))
    cw = float(cfg["char_width"])
    min_h = float(cfg["min_text_height_m"])
    ifc_prop = bool(cfg.get("ifc_property", True))
    items = list(elements or ())
    targets = scene_elements if isinstance(scene_elements, dict) else {}

    def store(el, text: str) -> None:
        _set_ifc_label(targets.get(getattr(el, "id", None), el), text, ifc_prop)

    def count(kind: str, ok: bool) -> None:
        bucket = stats["placed" if ok else "skipped"]
        bucket[kind] = bucket.get(kind, 0) + 1

    def emit(kind: str, xy, z: float, text: str, h: float, rot: float, element=None) -> None:
        entity = _text_entity(frame, xy, z, text, h, rot)
        own = own_names(element)
        if own and own[0] in text:  # both names, for the language of the drawing
            entity.update(names_entry(text, text.replace(own[0], own[1])))
        if element is not None and getattr(element, "id", None):  # the label carries the element id of its IFC product
            from samcloud.outdoor_model.element_ids import tag_element
            tag_element(entity, element)
        out.setdefault(LABEL_LAYERS.get(kind, NAME_LAYER), []).append(entity)

    # 1) buildings first (largest, most important); always labelled, shrunk to fit when possible
    for el in items:
        if not isinstance(el, BuildingElement):
            continue
        try:
            ring = np.asarray(_ring_from_mesh(el), dtype=float)
            footprint = Polygon(ring[:, :2]).buffer(0)
            if footprint.geom_type != "Polygon":
                footprint = max(getattr(footprint, "geoms", [footprint]), key=lambda g: g.area)
            (pset, _q), _roof, _wall = building_props(el, offset)
            eave, ridge = pset.get("Traufhoehe_LN02"), pset.get("Firsthoehe_LN02")
            name = (own_names(el) or [BUILDING_TEXT.format(number=_building_number(el))])[0]
            if eave is None or ridge is None:
                heights = ""
            elif float(ridge) - float(eave) < float(cfg["flat_roof_tolerance_m"]):
                heights = ROOF_FLAT_TEXT.format(height=_fmt(ridge))
            else:
                heights = ROOF_RIDGE_TEXT.format(ridge=_fmt(ridge), eave=_fmt(eave))
            z = float(np.min(ring[:, 2])) if len(ring) else 0.0
            rot = readable_angle(_main_angle(footprint))
            try:
                anchor = polylabel(footprint, tolerance=0.1)
            except Exception:  # noqa: BLE001
                anchor = footprint.representative_point()
            h = float(cfg["building_text_height_m"])
            placed = False
            while not placed:
                normal = np.array([-math.sin(math.radians(rot)), math.cos(math.radians(rot))])
                lines = [t for t in (name, heights, GREEN_ROOF_TEXT if pset.get("GreenRoof") else "") if t]
                shift = 0.75 * h
                centres = [np.array([anchor.x, anchor.y]) + normal * shift * (len(lines) - 1 - 2 * i) for i in range(len(lines))]
                boxes = [text_box(cxy, t, h if i == 0 else 0.7 * h, rot, cw) for i, (cxy, t) in enumerate(zip(centres, lines))]
                fits = all(footprint.buffer(0.05).contains(b) for b in boxes) and all(placer.free(b) for b in boxes)
                if fits or h * 0.8 < min_h:
                    for b in boxes:
                        placer.add(b)
                    for i, (cxy, t) in enumerate(zip(centres, lines)):
                        emit("building", cxy, z, t, h if i == 0 else 0.7 * h, rot, el)
                    placed = True
                else:
                    h *= 0.8
            store(el, "; ".join(t for t in (name, heights) if t))
            count("building", True)
        except Exception as exc:  # noqa: BLE001 - one broken building must not drop all labels
            LOGGER.warning("building label skipped for %s: %s", getattr(el, "id", "?"), exc)
            count("building", False)

    # 2) line objects: site walls, fences, curbs; a piece of a run whose label (same text) is already this close shares it
    reuse = max(float(cfg.get("reuse_label_m", 0.0) or 0.0), 0.0)
    placed_lines: list[tuple[str, Point]] = []
    for el in items:
        try:
            if isinstance(el, SiteWallElement):
                kind = "site_wall"
                name = NAMES["site_wall_view" if (el.evidence or {}).get("thickness_source") == "view_face" else kind]
                axis = np.asarray(el.params.axis, dtype=float) if el.params.axis else None
                if axis is None or len(axis) < 2:
                    ring = np.asarray(el.params.footprint, dtype=float)
                    if len(ring) < 3:
                        continue
                    poly = Polygon(ring[:, :2])
                    rect = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
                    e = np.diff(np.vstack([rect, rect[:1]]), axis=0)
                    k = int(np.argmax(np.hypot(e[:, 0], e[:, 1])))
                    axis = np.vstack([rect[k], rect[(k + 1) % 4]])
                pset, _q = site_wall_props(el, offset)
                value = pset.get("Hoehe_mittel_m")
                clearance = float(el.params.thickness or 0.2) / 2.0 + 0.05
                z = float(el.params.base_z)
                side = 0
                min_len = float(cfg["min_line_length_m"])
            elif isinstance(el, FenceElement):
                kind = "fence"
                name = NAMES[kind]
                axis = np.asarray(el.params.axis, dtype=float)
                pset, _q = fence_props(el, offset)
                value = pset.get("Hoehe_mittel_m")
                clearance = 0.1
                z = float(np.min(el.params.bottom_z)) if el.params.bottom_z is not None and len(el.params.bottom_z) else float(axis[:, 2].min())
                side = 0
                min_len = float(cfg["min_line_length_m"])
            elif isinstance(el, CurbElement):
                kind = "curb"
                name = NAMES[kind]
                axis = np.asarray(el.params.axis, dtype=float)
                origin = getattr(el.param_origin.get("foot_z"), "value", el.param_origin.get("foot_z"))
                measured = el.params.foot_z is not None and origin == "measured" and not bool(el.evidence.get("flush", False))
                if not measured and not own_names(el):
                    count(kind, False)
                    continue   # the reveal was not measured (or the curb is flush): nothing to write
                pset, _q = curb_props(el, offset)
                value = pset.get("Anschlag_mittel_m") if measured else None
                clearance = float(el.params.width or 0.12) / 2.0 + 0.05
                z = float(axis[:, 2].min())
                road = int(el.params.road_side or 0)
                side = -road   # road on the left (+1): the label goes to the right
                min_len = float(cfg["min_curb_length_m"])
            else:
                continue
            if len(axis) < 2:
                count(kind, False)
                continue
            xy = axis[:, :2]
            own = own_names(el)
            name = own[0] if own else name
            text = HEIGHT_TEXT.format(name=name, height=_fmt(value)) if value is not None else name
            short = SHORT_HEIGHT_TEXT.format(height=_fmt(value)) if value is not None and not own else name
            if reuse > 0.0 and kind != "curb":
                axis_line = LineString(xy)
                if any(t == text and axis_line.distance(p) <= reuse for t, p in placed_lines):
                    store(el, text)
                    count(kind, True)
                    continue
            found, placed_text = None, text
            if float(np.hypot(*np.diff(xy, axis=0).T).sum()) >= min_len:
                found = _line_label(placer, xy, text, float(cfg["line_text_height_m"]), min_h, cw, prefer_side=side, clearance=clearance)
            if found is None and kind != "curb":
                placed_text = short
                # Every wall / fence labelled: a short piece or a crowded place gets the short text (height only),
                # further out if needed, and as the last resort the label is placed even where it touches another one
                for extra in (0.0, 0.3, 0.6):
                    found = _line_label(placer, xy, short, float(cfg["line_text_height_m"]), min_h, cw, prefer_side=side,
                                        clearance=clearance + extra)
                    if found is not None:
                        break
                if found is None:
                    found = _forced_line_label(placer, xy, short, min_h, cw, clearance)
            if found is None:
                count(kind, False)
                continue
            (px, py), rot, h = found
            emit(kind, (px, py), z, placed_text, h, rot, el)
            placed_lines.append((text, Point(px, py)))
            store(el, text)
            count(kind, True)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("line label skipped for %s: %s", getattr(el, "id", "?"), exc)

    # 3) pavement areas last (they have the most room)
    spacing = max(float(cfg["area_label_spacing_m"]), 5.0)
    min_area = float(cfg["min_area_m2"])
    for el in items:
        if not isinstance(el, PavementElement):
            continue
        try:
            own = own_names(el)
            text = own[0] if own else PAVEMENT_NAMES.get(str(el.params.kind))
            footprint = element_footprint(el)
            if text is None or footprint is None or footprint.area < min_area and not own:
                continue
            footprint = footprint.buffer(0) if not footprint.is_valid else footprint
            v = np.asarray(el.params.vertices, dtype=float)
            z = float(np.median(v[:, 2])) if len(v) else 0.0
            parts = [footprint] if footprint.geom_type == "Polygon" else list(getattr(footprint, "geoms", []))
            any_placed = False
            for part in parts:
                if part.area < min_area:
                    continue
                if part.area <= spacing * spacing:
                    regions = [part]
                else:   # one label per grid cell of the large area
                    x0, y0, x1, y1 = part.bounds
                    regions = []
                    for gx in np.arange(math.floor(x0 / spacing) * spacing, x1, spacing):
                        for gy in np.arange(math.floor(y0 / spacing) * spacing, y1, spacing):
                            piece = part.intersection(box(gx, gy, gx + spacing, gy + spacing))
                            for q in ([piece] if piece.geom_type == "Polygon" else list(getattr(piece, "geoms", []))):
                                if q.geom_type == "Polygon" and q.area >= max(min_area, 0.15 * spacing * spacing):
                                    regions.append(q)
                for region in regions:
                    found = _area_label(placer, region, text, float(cfg["area_text_height_m"]), min_h, cw)
                    if found is None:
                        continue
                    (px, py), rot, h = found
                    emit("pavement", (px, py), z, text, h, rot, el)
                    any_placed = True
            if not any_placed and parts:
                # Every element labelled: no free place inside -> the type at the middle of the largest part
                part = max(parts, key=lambda g: g.area)
                try:
                    anchor = polylabel(part, tolerance=0.1)
                except Exception:  # noqa: BLE001
                    anchor = part.representative_point()
                rot = readable_angle(_main_angle(part))
                placer.add(text_box((anchor.x, anchor.y), text, min_h, rot, cw))
                emit("pavement", (anchor.x, anchor.y), z, text, min_h, rot, el)
                any_placed = True
            if any_placed:
                store(el, text)
            count("pavement", any_placed)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("pavement label skipped for %s: %s", getattr(el, "id", "?"), exc)

    # 4) given names of the kinds without a label of their own; furniture and custom elements draw theirs (``custom.py``)
    for el in items:
        own = own_names(el)
        if own is None or isinstance(el, (BuildingElement, SiteWallElement, FenceElement, CurbElement, PavementElement, FurnitureElement)):
            continue
        try:
            points = _points_of(el)
            h = float(cfg["line_text_height_m"])
            xy = (float(points[:, 0].mean()), float(points[:, 1].mean()) + 1.5 * h)
            placer.add(text_box(xy, own[0], h, 0.0, cw))
            emit("name", xy, float(points[:, 2].max()), own[0], h, 0.0, el)
            store(el, own[0])
            count("name", True)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("name skipped for %s: %s", getattr(el, "id", "?"), exc)
            count("name", False)
    if report is not None:
        report.update(stats)
    return out
