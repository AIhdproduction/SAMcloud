# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor DXF entities of the scene elements the other builders do not draw: custom elements of the AI assistant
(``add_custom_element``: bollards, distribution boxes, canopies, roof parts ...) and any other ``FurnitureElement``.

Rule: every element that lands in the IFC also appears in the DXF.  The IFC writes a custom element as an
``IfcBuildingElementProxy`` (or ``IfcFurniture``) with one solid per primitive; the DXF gets

* the plan outline of the whole element (union of its parts) as a closed LWPOLYLINE with ``elevation`` = bottom and
  ``thickness`` = height (an extruded prism in CAD: the same position, size and heights as the IFC body),
* the outline of every part that differs from the whole outline (stacked roof parts, a canopy on posts),
* two texts: the element's name (with its German and English name, ``_names``) and ``<category> h=<height>`` (German baked in the result like every outdoor label,
  translated by :mod:`samcloud.dxf.text_language` on export: ``names`` ``building_part`` / ``site_furniture``),

all tagged with the element id, IFC class and IFC GlobalId (XDATA ``SAMCLOUD``, :mod:`samcloud.outdoor_model.element_ids`)
so the DXF = IFC check finds them without geometric guessing.

Layers (code defaults, ``config/dxf_layers.yaml`` ``outdoor_extra_layers`` may override the style): ``S-BLDG-PART`` for
``building_part``, ``S-SITE-FURN`` for ``site`` / ``fixture`` / ``furniture``, texts on ``<layer>-TEXT``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from samcloud.dxf.text_language import names_entry
from samcloud.outdoor_model.element_ids import tag

LAYER_BUILDING_PART = "S-BLDG-PART"
LAYER_SITE_FURNITURE = "S-SITE-FURN"
TEXT_SUFFIX = "-TEXT"
CATEGORY_LAYER = {"building_part": LAYER_BUILDING_PART, "site": LAYER_SITE_FURNITURE, "fixture": LAYER_SITE_FURNITURE,
                  "furniture": LAYER_SITE_FURNITURE}
# German display names baked into the result (text_language translates them via dxf_labels.json "names")
CATEGORY_TEXT = {LAYER_BUILDING_PART: "Gebäudeteil", LAYER_SITE_FURNITURE: "Ausstattung"}
LAYER_STYLES: dict[str, dict[str, Any]] = {
    LAYER_BUILDING_PART: {"color": 23, "linetype": "CONTINUOUS", "lineweight": 25},
    LAYER_SITE_FURNITURE: {"color": 41, "linetype": "CONTINUOUS", "lineweight": 18},
    LAYER_BUILDING_PART + TEXT_SUFFIX: {"color": 7, "linetype": "CONTINUOUS"},
    LAYER_SITE_FURNITURE + TEXT_SUFFIX: {"color": 7, "linetype": "CONTINUOUS"},
}
TEXT_HEIGHT_M = 0.25
SAME_RING_M = 0.002


def _kind(element: Any) -> str:
    kind = getattr(element, "kind", "")
    return str(getattr(kind, "value", kind))


def _extra(element: Any) -> dict[str, Any]:
    params = getattr(element, "params", None)
    extra = dict(getattr(params, "model_extra", None) or {})
    for key in ("footprint", "z_bottom", "z_top", "parts", "custom", "label", "object_type"):
        if key not in extra and getattr(params, key, None) is not None:
            extra[key] = getattr(params, key)
    return extra


def is_drawn_here(element: Any) -> bool:
    """A furniture / custom element with a plan footprint (what this builder draws)."""
    if _kind(element) != "furniture":
        return False
    extra = _extra(element)
    return len(extra.get("footprint") or []) >= 3 or any(len(part.get("footprint") or []) >= 3
                                                         for part in extra.get("parts") or [] if isinstance(part, dict))


def category_of(element: Any) -> str:
    custom = _extra(element).get("custom")
    category = str((custom or {}).get("category") or "") if isinstance(custom, dict) else ""
    if not category:
        layer = str(_extra(element).get("layer") or "")
        category = "site" if layer.startswith("SITE") else "furniture"
    return category


def layer_of(element: Any) -> str:
    return CATEGORY_LAYER.get(category_of(element), LAYER_SITE_FURNITURE)


def ifc_class(element: Any) -> str:
    return str(getattr(element, "ifc_class", "") or "IfcBuildingElementProxy")


def _ring(points: Any) -> np.ndarray | None:
    ring = np.asarray(points or [], dtype=float)
    if ring.ndim != 2 or len(ring) < 3 or ring.shape[1] < 2:
        return None
    ring = ring[:, :2]
    if np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]
    return ring if len(ring) >= 3 else None


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    for shift in range(len(a)):  # same ring with another start vertex
        if np.allclose(np.roll(a, shift, axis=0), b, atol=SAME_RING_M):
            return True
    return False


def outline(element: Any) -> tuple[np.ndarray | None, float | None, float | None]:
    """(plan ring local metres, bottom, top local z) of the whole element (its footprint = union of the parts)."""
    extra = _extra(element)
    parts = [part for part in extra.get("parts") or [] if isinstance(part, dict)]
    ring = _ring(extra.get("footprint"))
    if ring is None and parts:
        from shapely.geometry import Polygon
        from shapely.ops import unary_union

        polygons = [Polygon(r).buffer(0) for r in (_ring(part.get("footprint")) for part in parts) if r is not None]
        union = unary_union(polygons) if polygons else None
        if union is not None and not union.is_empty:
            union = union if union.geom_type == "Polygon" else union.convex_hull
            ring = _ring(list(union.exterior.coords))
    bottoms = [float(v) for v in [extra.get("z_bottom"), *(part.get("z_bottom") for part in parts)] if v is not None]
    tops = [float(v) for v in [extra.get("z_top"), *(part.get("z_top") for part in parts)] if v is not None]
    return ring, (min(bottoms) if bottoms else None), (max(tops) if tops else None)


def _lv95_ring(frame: Any, ring: np.ndarray, z: float) -> list[list[float]]:
    points = frame.to_lv95(np.column_stack([ring, np.full(len(ring), float(z))]))
    return [[float(v) for v in point] for point in points]


def _polyline(frame: Any, ring: np.ndarray, bottom: float, top: float, element: Any) -> dict[str, Any]:
    points = _lv95_ring(frame, ring, bottom)
    entity = {"type": "lwpolyline", "points": points, "closed": True, "elevation": float(points[0][2]),
              "thickness": round(max(0.0, float(top) - float(bottom)), 4)}
    return tag(entity, str(element.id), ifc_class(element))


def _text(frame: Any, xy: Iterable[float], z: float, text: str, height: float, element: Any) -> dict[str, Any]:
    x, y = (float(v) for v in list(xy)[:2])
    point = frame.to_lv95(np.array([x, y, float(z)]))
    entity = {"type": "text", "text": text, "point": [float(v) for v in point], "height": float(height),
              "rotation": 0.0, "align": "MIDDLE_CENTER"}
    return tag(entity, str(element.id), ifc_class(element))


def _height_text(value: float) -> str:
    return f"{value:.2f}"


def to_dxf_entities(elements: Iterable[Any], frame: Any, *, config: dict | None = None) -> dict[str, list[dict]]:
    """``{layer: [entity, ...]}`` (LV95) of the furniture / custom elements of ``elements`` (see the module doc)."""
    from shapely.geometry import Polygon

    text_height = TEXT_HEIGHT_M
    try:
        configured = ((config or {}).get("labels") or {}).get("text_height")
        if configured:
            text_height = float(configured)
    except (TypeError, ValueError, AttributeError):
        text_height = TEXT_HEIGHT_M
    out: dict[str, list[dict]] = {}
    for element in elements or ():
        if not is_drawn_here(element):
            continue
        ring, bottom, top = outline(element)
        if ring is None or bottom is None or top is None:
            continue
        layer = layer_of(element)
        rows = out.setdefault(layer, [])
        rows.append(_polyline(frame, ring, bottom, top, element))
        seen = [ring]
        for part in _extra(element).get("parts") or []:
            if not isinstance(part, dict):
                continue
            part_ring = _ring(part.get("footprint"))
            if part_ring is None or part.get("z_bottom") is None or part.get("z_top") is None:
                continue
            if any(_same(part_ring, other) for other in seen):
                continue
            seen.append(part_ring)
            rows.append(_polyline(frame, part_ring, float(part["z_bottom"]), float(part["z_top"]), element))
        try:
            anchor = Polygon(ring).buffer(0).representative_point()
            xy = (anchor.x, anchor.y)
        except Exception:  # noqa: BLE001 - a broken ring: its centroid
            xy = tuple(ring.mean(axis=0))
        name = str(_extra(element).get("label") or getattr(element, "name", "") or element.id)[:40]
        texts = out.setdefault(layer + TEXT_SUFFIX, [])
        size = min(text_height, max(0.08, float(np.ptp(ring, axis=0).min()) * 0.6))
        texts.append({**_text(frame, (xy[0], xy[1] + size * 0.7), top, name, size, element),
                      **names_entry(name, _extra(element).get("label_en"))})
        texts.append(_text(frame, (xy[0], xy[1] - size * 0.7), top,
                           f"{CATEGORY_TEXT[layer]} h={_height_text(top - bottom)}", size, element))
    return out


def style_result(result: Any, configured: Iterable[str] = ()) -> Any:
    """Code-default colour / linetype / lineweight of the custom-element layers in an assembled DXF result (in place), unless
    ``config/dxf_layers.yaml`` already styles them (``configured``)."""
    known = set(configured)
    for layer, style in LAYER_STYLES.items():
        if layer not in (getattr(result, "layers", None) or {}) or layer in known:
            continue
        result.layer_colors[layer] = int(style["color"])
        result.layer_linetypes[layer] = str(style.get("linetype", "CONTINUOUS"))
        result.layer_styles[layer] = {key: style[key] for key in ("lineweight",) if key in style}
    return result


def category_counts(elements: Iterable[Any]) -> dict[str, int]:
    rows = [element for element in elements or () if is_drawn_here(element)]
    return {"custom_element": len(rows)}


__all__ = ["CATEGORY_LAYER", "LAYER_BUILDING_PART", "LAYER_SITE_FURNITURE", "LAYER_STYLES", "category_counts",
           "category_of", "ifc_class", "is_drawn_here", "layer_of", "outline", "style_result", "to_dxf_entities"]
