# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Which model attribute of an outdoor element lands where in the IFC and the DXF.

The outdoor model (scene elements) carries its attributes in ``params`` (typed parameters), ``evidence`` (measurement
facts) and ``status``.  :data:`SPEC` maps every such attribute of every outdoor element type to

* ``ifc``: the IFC property / quantity names (any pset or qto of the element's product or of its derived products,
  e.g. the IfcRoof of a building) that carry it, ``@geom`` when the product body is the attribute (mesh vertices) and
* ``dxf``: the DXF keys -- block attribute tags of an INSERT, ``SAMCLOUD_ATTR`` XDATA keys (:func:`dxf_attributes`,
  written on every DXF entity of the element by :func:`samcloud.outdoor_model.element_ids.tag_element`), ``@geom``
  (the drawn geometry) or ``@label`` (a visible text) -- for the attributes that matter in a plan (``important``).

Evidence keys without an explicit mapping travel as ``Evidence_<key>`` in ``SAMcloud_Herkunft``.  An attribute that is
neither mapped nor an evidence key is reported as ``unmapped`` by :func:`samcloud.assistant.quality.outdoor_attributes.
export_attribute_coverage` -- so a new parameter cannot silently miss the exports.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

GEOM = "@geom"
LABEL = "@label"


@dataclass(frozen=True)
class TypeSpec:
    category: str                                   # report name (building, roof, window, tree, ...)
    ifc: Mapping[str, tuple[str, ...]]              # model attribute -> IFC property names (any)
    dxf: Mapping[str, tuple[str, ...]] = field(default_factory=dict)   # important attribute -> DXF keys (any)
    internal: tuple[str, ...] = ()                  # working data, not an attribute of the built object


_LV95 = ("LV95_E",)
# Evidence keys that the provenance set renames or that a category property already carries.
EVIDENCE_NAMES: dict[str, tuple[str, ...]] = {
    "points": ("Points",), "rmse": ("RMSE_m", "RMSE_Dach_m"), "views": ("Ansichten_Anzahl",), "lod": ("LoD",),
    "roundness": ("Rundheit",), "length_m": ("Laenge_m",), "area_m2": ("Flaeche_m2",), "polygon_area_m2": ("Flaeche_m2",),
    "reveal_m": ("Anschlag_mittel_m",), "flush": ("Buendig",), "flush_stations": ("Buendig_Laenge_m",),
    "gutter": ("Breite_Herkunft", "Wasserstein"), "gutter_width_m": ("Wasserstein_Breite_m",), "height_m": ("Hoehe_mittel_m", "Hoehe_m"),
    "thickness_m": ("Dicke_m",), "triangle_count": ("Dreiecke",), "road_side": ("Strassenseite",), "face_indices": (GEOM,),
    "snapped": ("Eingerastet",), "standard": ("Normgroesse",), "diameter_measured_m": ("Durchmesser_gemessen_m",),
    "z_deckel_local": ("Deckelhoehe_LN02",), "lawn_triangle_indices": (GEOM,), "width_m": ("Breite_m", "Evidence_width_m"),
    "green_roof": ("GreenRoof",), "marking_type": ("Typ",),
}

SPEC: dict[str, TypeSpec] = {
    "TreeElement": TypeSpec("tree", {
        "trunk_xy": ("Stamm_LV95_E",), "base_z": ("Fusshoehe_LN02",), "height": ("Hoehe_m",), "crown_diameter": ("Kronendurchmesser_m",),
        "trunk_diameter": ("Stammdurchmesser_m",), "crown_shape": ("Kronenform",), "crown_base_z": ("Kronenansatz_LN02",),
        "crown_offset": ("Kronenmitte_LV95_E",), "trunk_measured": ("StammGemessen",), "crown_width_x": ("Kronenbreite_X_m",),
        "crown_width_y": ("Kronenbreite_Y_m",)},
        {"height": ("HEIGHT",), "crown_diameter": ("CROWN_DIA", "KRONE"), "trunk_diameter": ("TRUNK_DIA",), "crown_base_z": ("CROWN_BASE",),
         "trunk_xy": (GEOM,), "crown_shape": ("SHAPE",), "crown_width_x": ("CROWN_W_X",), "crown_width_y": ("CROWN_W_Y",),
         "trunk_measured": ("TRUNK_SRC",)}),
    "ShrubElement": TypeSpec("shrub", {"outline": ("Grundflaeche_m2", "Breite_m"), "base_z": ("Fusshoehe_LN02",), "height": ("Hoehe_m",)},
                             {"outline": (GEOM,), "height": ("HEIGHT",)}),
    "BuildingElement": TypeSpec("building", {
        "vertices": (GEOM, "Grundflaeche_m2"), "triangles": (GEOM, "Dreiecke"), "face_roles": ("Dachflaeche_m2", "Fassadenflaeche_m2"),
        "roof_slabs": ("Dachflaechen_Anzahl",), "canopies": ("Lichte_Hoehe_m",), "roof_fills": ("Beleg",), "green_roof": ("GreenRoof",)},
        {"vertices": (GEOM,), "green_roof": ("GreenRoof", LABEL), "face_roles": ("Gebaeudehoehe_m",)},
        internal=("canopy_candidates",)),
    "WallElement": TypeSpec("wall", {
        "start": (GEOM, "Laenge_m"), "end": (GEOM, "Laenge_m"), "thickness": ("Dicke_m",), "height": ("Hoehe_m",),
        "base_offset": ("Fusshoehe_Versatz_m",), "justification": ("Ausrichtung",), "layers": ("Schichten",), "function": ("Funktion",),
        "load_bearing": ("Tragend",)},
        {"start": (GEOM,), "height": ("Hoehe_m",), "thickness": ("Dicke_m",)}),
    "OpeningElement": TypeSpec("opening", {
        "host_wall_id": ("Wand",), "position_along_axis": ("Position_Wand_m",), "width": ("Breite_m",), "height": ("Hoehe_m",),
        "sill_height": ("Bruestungshoehe_m", "Schwellenhoehe_m"), "reveal_depth": ("Leibungstiefe_m",), "inside_side": ("Innenseite",)}),
    "WindowElement": TypeSpec("window", {
        "opening_id": ("Oeffnung",), "operation": ("Oeffnungsart",), "frame_depth": ("Rahmentiefe_m",), "sill_projection": ("Fensterbank_Ueberstand_m",),
        "sill_thickness": ("Fensterbank_Dicke_m",), "mullion_positions": ("Sprossen_m",),
        # the opening's dimensions are the window's (OpeningElement params, written on the window product)
        "width": ("Breite_m",), "height": ("Hoehe_m",), "sill_height": ("Bruestungshoehe_m",)},
        {"opening_id": (GEOM,), "width": ("Breite_m",), "height": ("Hoehe_m",), "sill_height": ("Bruestungshoehe_m",)}),
    "DoorElement": TypeSpec("door", {
        "opening_id": ("Oeffnung",), "operation": ("Oeffnungsart",), "swing_side": ("Anschlagseite",), "frame_depth": ("Rahmentiefe_m",),
        "lining_thickness": ("Futterdicke_m",), "glazed": ("Verglast",),
        "width": ("Breite_m",), "height": ("Hoehe_m",), "sill_height": ("Schwellenhoehe_m",)},
        {"opening_id": (GEOM,), "width": ("Breite_m",), "height": ("Hoehe_m",)}),
    "StairElement": TypeSpec("stair", {
        "start": ("LV95_E",), "direction": ("Laufrichtung_Grad",), "base_offset": ("Fusshoehe_LN02",), "width": ("Breite_m",),
        "step_count": ("Stufenanzahl",), "riser_height": ("Steigung_m",), "tread_length": ("Auftritt_m",), "flights": ("Lauflaenge_m", GEOM),
        "nosing": ("Nasenueberstand_m",), "landing_thickness": ("Podestdicke_m",)},
        {"start": (GEOM,), "step_count": ("Stufenanzahl", LABEL), "riser_height": ("Steigung_m", LABEL), "tread_length": ("Auftritt_m", LABEL),
         "width": ("Breite_m",)}),
    "CurbElement": TypeSpec("curb", {
        "axis": (GEOM, "Laenge_m"), "width": ("Breite_m",), "height": ("Hoehe_m",), "curb_sweep": ("Profil",), "foot_z": ("Anschlag_mittel_m",),
        "road_side": ("Strassenseite",), "gutter_width": ("Wasserstein_Breite_m", "Wasserstein"), "gutter_thickness": ("Dicke_m", "Wasserstein_Dicke_m"),
        "embed": ("Einbindetiefe_m",), "gutter_axis": (GEOM,), "gutter_z_outer": (GEOM,), "gutter_measured": ("Breite_Herkunft",)},
        {"axis": (GEOM,), "height": ("Hoehe_m", LABEL)}),
    "FenceElement": TypeSpec("fence", {"axis": (GEOM, "Laenge_m"), "height": ("Hoehe_mittel_m",), "bottom_z": ("Unterkante_min_LN02",),
                                       "thickness": ("Dicke_m",)},
                             {"axis": (GEOM,), "height": ("Hoehe_mittel_m", LABEL)}),
    "SiteWallElement": TypeSpec("retaining_wall", {
        "footprint": (GEOM, "Grundflaeche_m2"), "axis": ("Laenge_m",), "thickness": ("Dicke_m",), "base_z": ("Unterkante_min_LN02",),
        "top_z": ("Oberkante_max_LN02",), "top_z_axis": ("Hoehe_max_m",), "base_z_axis": ("Unterkante_min_LN02",)},
        {"footprint": (GEOM,), "top_z": ("Hoehe_mittel_m", LABEL), "thickness": ("Dicke_m", "Dicke_gemessen")}),
    "ManholeElement": TypeSpec("manhole", {"center": ("LV95_E",), "diameter": ("Durchmesser_m",), "type": ("Typ",), "thickness": ("Deckeldicke_m",)},
                               {"center": (GEOM, "Z_DECKEL"), "diameter": (GEOM, "Durchmesser_m"), "type": ("TYP",)}),
    "PavementElement": TypeSpec("pavement", {"vertices": (GEOM, "Flaeche_m2"), "triangles": (GEOM, "Dreiecke", "Flaeche_m2"), "kind": ("Art",),
                                             "thickness": ("Aufbaudicke_m",)},
                                {"vertices": (GEOM,), "kind": (LABEL, "Art")}),
    "MarkingElement": TypeSpec("road_marking", {"points": (GEOM, "Laenge_m"), "holes": (GEOM,), "closed": ("Geschlossen",)},
                               {"points": (GEOM,), "holes": (GEOM,), "closed": ("Geschlossen",)}),
    "TerrainElement": TypeSpec("terrain", {"vertices": (GEOM, "Flaeche_m2"), "triangles": (GEOM, "Dreiecke")}, {"vertices": (GEOM,)}),
    "VegetationAreaElement": TypeSpec("lawn", {"outline": (GEOM, "Flaeche_m2"), "base_z": ("Hoehe_mittel_LN02",), "height": ("Hoehe_m",)},
                                      {"outline": (GEOM,)}),
    "FurnitureElement": TypeSpec("site_furniture", {
        "footprint": ("Length", "Width"), "z_bottom": ("ZMin",), "z_top": ("Height",), "parts": ("PartCount",), "label": ("Label",),
        "object_type": ("SemanticLabel", "CatalogueKind"), "layer": ("Layer",), "mounting": ("Montage",), "custom": ("Benutzerdefiniert",)},
        {"footprint": (GEOM,), "label": (LABEL,)}),
}
# Opening attributes that the window / door product carries (the opening has no product of its own in the plan view).
OPENING_ON_FILLING = {"width": "width", "height": "height", "sill_height": "sill_height"}


def _value_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple, dict, set)) and len(value) == 0:
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    if isinstance(value, str) and not value.strip():
        return False
    return True


def model_attributes(element: Any) -> dict[str, Any]:
    """Every attribute the model holds for an element: params fields (and extra params) with a value, evidence (prefixed
    ``evidence.``) and ``status``."""
    out: dict[str, Any] = {}
    params = getattr(element, "params", None)
    if params is not None:
        data = dict(getattr(params, "__dict__", {}) or {})
        data.update(getattr(params, "__pydantic_extra__", None) or {})
        for key, value in data.items():
            if _value_present(value):
                out[key] = value
    for key, value in (getattr(element, "evidence", None) or {}).items():
        if _value_present(value):
            out[f"evidence.{key}"] = value
    if type(element).__name__ == "CurbElement" and not float(getattr(params, "gutter_width", 0.0) or 0.0) > 0:
        for key in ("gutter_thickness", "gutter_axis", "gutter_z_outer"):  # no gutter stone: its defaults describe nothing
            out.pop(key, None)
    if getattr(element, "status", None) is not None:
        out["status"] = getattr(element.status, "value", element.status)
    return out


def ifc_names(type_name: str, attribute: str) -> tuple[str, ...] | None:
    """IFC property names carrying ``attribute`` (None: unmapped)."""
    if attribute == "status":
        return ("Status",)
    if attribute.startswith("evidence."):
        key = attribute.split(".", 1)[1]
        return EVIDENCE_NAMES.get(key, ()) + (f"Evidence_{key}",)
    spec = SPEC.get(type_name)
    return None if spec is None else spec.ifc.get(attribute)


def _r(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def _len2(a: Iterable[float], b: Iterable[float]) -> float:
    a, b = list(a), list(b)
    return float(math.hypot(b[0] - a[0], b[1] - a[1]))


def dxf_attributes(element: Any, scene: Any = None) -> dict[str, Any]:
    """The important attributes of an element for the DXF (``SAMCLOUD_ATTR`` XDATA, metres, IFC property names as keys).

    ``scene`` resolves the opening of a window / door; without it the opening dimensions are left out."""
    kind = type(element).__name__
    p = getattr(element, "params", None)
    out: dict[str, Any] = {}
    try:
        if kind == "WallElement":
            out = {"Laenge_m": _r(_len2(p.start, p.end)), "Hoehe_m": _r(p.height), "Dicke_m": _r(p.thickness),
                   "Funktion": getattr(p.function, "value", p.function)}
        elif kind in ("WindowElement", "DoorElement"):
            opening = scene.elements.get(p.opening_id) if scene is not None else None
            if opening is not None:
                op = opening.params
                out = {"Breite_m": _r(op.width), "Hoehe_m": _r(op.height)}
                out["Bruestungshoehe_m" if kind == "WindowElement" else "Schwellenhoehe_m"] = _r(op.sill_height)
            out["Oeffnungsart"] = getattr(p.operation, "value", p.operation)
        elif kind == "CurbElement":
            out = {"Hoehe_m": _r(p.height), "Breite_m": _r(p.width)}
        elif kind == "FenceElement":
            axis = np.asarray(p.axis, dtype=float)
            bottom = np.asarray(p.bottom_z, dtype=float) if p.bottom_z is not None and len(p.bottom_z) == len(axis) else axis[:, 2] - p.height
            out = {"Hoehe_mittel_m": _r(float(np.mean(np.maximum(axis[:, 2], bottom) - bottom))), "Dicke_m": _r(p.thickness)}
        elif kind == "SiteWallElement":
            out = {"Hoehe_mittel_m": _r(float(p.top_z) - float(p.base_z or 0.0)), "Dicke_m": _r(p.thickness) if p.thickness else None}
            source = (element.evidence or {}).get("thickness_source")
            if source:  # A view face (one side seen) carries a thin body, not a measured thickness (as the IFC pset)
                out["Dicke_gemessen"] = source != "view_face"
        elif kind == "ManholeElement":
            out = {"Durchmesser_m": _r(p.diameter), "Typ": p.type}
        elif kind == "PavementElement":
            out = {"Art": {"road": "Strasse", "sidewalk": "Trottoir", "path": "Weg"}.get(str(p.kind), str(p.kind)), "Aufbaudicke_m": _r(p.thickness)}
        elif kind == "MarkingElement":
            out = {"Geschlossen": bool(p.closed)}
            if isinstance((element.evidence or {}).get("width_m"), (int, float)):
                out["Breite_m"] = _r(element.evidence["width_m"])
            from samcloud.environment.ortho_markings import marking_type_label
            if marking_type_label((element.evidence or {}).get("marking_type")):  # The marking type (DXF XDATA, IFC pset)
                out["Typ"] = marking_type_label(element.evidence["marking_type"])
        elif kind == "StairElement":
            out = {"Stufenanzahl": int(p.step_count), "Steigung_m": _r(p.riser_height), "Auftritt_m": _r(p.tread_length), "Breite_m": _r(p.width)}
        elif kind == "BuildingElement":
            green = (element.evidence or {}).get("green_roof")
            if isinstance(green, Mapping) and float(green.get("area_m2", 0.0) or 0.0) > 0:
                out["GreenRoof"] = True
                out["Gruendach_Flaeche_m2"] = _r(float(green["area_m2"]), 1)
            form = (element.evidence or {}).get("roof_form")
            if isinstance(form, Mapping) and form.get("form"):  # Recognised roof form (flat, gable, hip, barrel, ...)
                out["Dachform"] = str(form["form"])
                out["Dachform_Konfidenz"] = _r(float(form.get("confidence") or 0.0))
            v = np.asarray(p.vertices, dtype=float).reshape(-1, 3)
            if len(v):
                out["Gebaeudehoehe_m"] = _r(float(v[:, 2].max() - v[:, 2].min()))
    except (AttributeError, TypeError, ValueError, KeyError, IndexError):
        return {}
    return {key: value for key, value in out.items() if value is not None}


__all__ = ["EVIDENCE_NAMES", "GEOM", "LABEL", "OPENING_ON_FILLING", "SPEC", "TypeSpec", "dxf_attributes", "ifc_names", "model_attributes"]
