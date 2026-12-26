# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read-only access to the BIM viewer artefacts of a project (IFC, GLB, props.json, qa.json).

Layout: ``<project>/products/bim/<level_key>/`` with ``<project_name>_<level_key>.ifc``, ``model.glb``,
``props.json`` and ``qa.json``. The level key is the one the DXF page uses ("1", "site", ...).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

IfcStatus = Literal["missing", "fresh", "stale"]

GLB_NAME = "model.glb"
PROPS_NAME = "props.json"
QA_NAME = "qa.json"

_PROPS_CACHE: dict[Path, tuple[tuple[int, int], dict[str, Any]]] = {}


def bim_dir(project_root: Path | str, level_key: str) -> Path:
    """Folder holding the BIM artefacts of one level (may not exist)."""
    key = str(level_key)
    if not key or key in {".", ".."} or "/" in key or "\\" in key:
        raise ValueError(f"Invalid level key '{level_key}'")
    return Path(project_root) / "products" / "bim" / key


def find_ifc(project_root: Path | str, level_key: str) -> Path | None:
    """The IFC file of a level: ``props.json``'s ``ifc_file`` if present, else the newest ``*.ifc``."""
    folder = bim_dir(project_root, level_key)
    if not folder.is_dir():
        return None
    data = props(project_root, level_key)
    name = data.get("ifc_file") if data else None
    if isinstance(name, str) and name and Path(name).name == name:
        candidate = folder / name
        if candidate.is_file():
            return candidate
    matches = sorted(folder.glob("*.ifc"), key=lambda path: (path.stat().st_mtime, path.name))
    return matches[-1] if matches else None


def glb_path(project_root: Path | str, level_key: str) -> Path | None:
    """The viewer GLB of a level, or None."""
    path = bim_dir(project_root, level_key) / GLB_NAME
    return path if path.is_file() else None


def props_path(project_root: Path | str, level_key: str) -> Path | None:
    path = bim_dir(project_root, level_key) / PROPS_NAME
    return path if path.is_file() else None


BUILDING_KEY = "building"
"""Key of the combined multi-storey IFC (``products/bim/building``)."""


def has_building_viewer(project_root: Path | str) -> bool:
    """True when the combined building IFC has viewer assets (model.glb + readable props.json)."""
    return glb_path(project_root, BUILDING_KEY) is not None and bool(props(project_root, BUILDING_KEY))


def building_outdated(project_root: Path | str) -> bool:
    """True when the last export could not renew the building model (``outdated`` in building.json): it shows replaced storeys."""
    try:
        data = json.loads((bim_dir(project_root, BUILDING_KEY) / "building.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and bool(data.get("outdated"))


def default_ifc_key(project_root: Path | str, level_key: str | None, choice: str | None = None) -> str | None:
    """Key the IFC viewer shows: a still-valid ``choice``, else the building when it has viewer data, else ``level_key``."""
    building = has_building_viewer(project_root)
    if choice == BUILDING_KEY and building:
        return BUILDING_KEY
    if choice is not None and choice == level_key:
        return level_key
    return BUILDING_KEY if building else level_key


def props(project_root: Path | str, level_key: str) -> dict[str, Any]:
    """Parsed props.json (cached by mtime and size); an empty dict when missing or unreadable."""
    path = props_path(project_root, level_key)
    if path is None:
        return {}
    try:
        stat = path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        cached = _PROPS_CACHE.get(path)
        if cached is not None and cached[0] == signature:
            return cached[1]
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    _PROPS_CACHE[path] = (signature, data)
    return data


def qa(project_root: Path | str, level_key: str) -> dict[str, Any]:
    """Parsed qa.json, or an empty dict when missing or unreadable."""
    path = bim_dir(project_root, level_key) / QA_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def plan_model_file(project_root: Path | str, level_key: str) -> Path:
    """Location of the ortho plan_model.json that the IFC is built from (read only, may not exist)."""
    from samcloud.ortho.plan import clean_plan_cache_dir

    level = None if level_key == "site" else SimpleNamespace(id=str(level_key))
    return clean_plan_cache_dir(project_root, level) / "plan_model.json"  # type: ignore[arg-type]


def ifc_status(project_root: Path | str, level_key: str) -> IfcStatus:
    """'missing' / 'fresh' / 'stale': the single freshness rule of jobs.ifc_export_status (manifest + plan_model sha256)."""
    from samcloud.bim import jobs as bim_jobs

    bim_dir(project_root, level_key)  # validates the level key
    return bim_jobs.ifc_export_status(project_root, level_key)


CATEGORY_ORDER: tuple[str, ...] = (
    "walls", "ceilings", "ceiling_objects", "floors", "doors", "windows", "structure", "furniture", "sanitary", "appliances", "builtins", "spaces", "openings", "other",
)
CEILING_OBJECT_LAYER = "A-CLNG-OBJ"
HIDDEN_BY_DEFAULT: tuple[str, ...] = ("spaces", "openings", "ceilings")

_CLASS_CATEGORY: dict[str, str] = {
    "IfcWall": "walls", "IfcWallStandardCase": "walls", "IfcDoor": "doors", "IfcWindow": "windows",
    "IfcSpace": "spaces", "IfcOpeningElement": "openings", "IfcFurniture": "furniture",
    "IfcSanitaryTerminal": "sanitary", "IfcElectricAppliance": "appliances", "IfcSystemFurnitureElement": "builtins",
    # lamps, TV, radiators are fixtures/equipment from the scan: shown with the appliances (no "other" leftovers)
    "IfcLightFixture": "appliances", "IfcAudioVisualAppliance": "appliances", "IfcSpaceHeater": "appliances",
    "IfcColumn": "structure", "IfcBeam": "structure", "IfcStair": "structure", "IfcStairFlight": "structure",
    "IfcRailing": "structure", "IfcRamp": "structure", "IfcRampFlight": "structure", "IfcMember": "structure",
    "IfcPlate": "structure", "IfcFooting": "structure", "IfcChimney": "structure",
    "IfcCurtainWall": "walls", "IfcRoof": "ceilings", "IfcFurnishingElement": "furniture",
    # only ever written for objects on the ceiling
    "IfcSensor": "ceiling_objects", "IfcAirTerminal": "ceiling_objects", "IfcFireSuppressionTerminal": "ceiling_objects",
}
_CEILING_TYPES = {"ROOF", "USERDEFINED", "CEILING"}
_COVERING_CATEGORY = {"CEILING": "ceilings", "FLOORING": "floors", "CLADDING": "walls", "SKIRTINGBOARD": "walls", "MOLDING": "walls", "ROOFING": "ceilings"}
# DXF layer of a scanned object -> category, for IFC classes that do not say it themselves (IfcBuildingElementProxy)
_LAYER_CATEGORY = {"A-FURN": "furniture", "A-OBEN": "furniture", "A-EINB": "builtins"}


def category_of(ifc_class: str, predefined_type: str | None = None, layer: str | None = None) -> str:
    """Viewer category key of an IFC element (several classes/types share one checkbox).

    ``layer`` (``SAMcloud_Scan.Layer``) separates what hangs on the ceiling: it has its own checkbox and stays visible
    while the ceilings themselves are hidden.
    """
    if layer == CEILING_OBJECT_LAYER:
        return "ceiling_objects"
    kind = (predefined_type or "").upper()
    if ifc_class == "IfcSlab":
        return "structure" if kind == "LANDING" else "ceilings" if kind in _CEILING_TYPES else "floors"
    if ifc_class == "IfcCovering":
        return _COVERING_CATEGORY.get(kind, "other")
    return _CLASS_CATEGORY.get(ifc_class) or _LAYER_CATEGORY.get(layer or "", "other")


OUTDOOR_CATEGORY_ORDER: tuple[str, ...] = (
    "terrain", "pavements", "paths", "sidewalks", "curbs", "gutters", "buildings", "roofs", "site_walls", "fences",
    "trees", "shrubs", "manholes", "markings", "site_furniture", "other",
)
# A model with outdoor elements may hold storeys as well: site categories first, then the indoor ones.
SITE_CATEGORIES: frozenset[str] = frozenset(OUTDOOR_CATEGORY_ORDER) - {"other"}
VIEWER_CATEGORY_ORDER: tuple[str, ...] = OUTDOOR_CATEGORY_ORDER[:-1] + CATEGORY_ORDER
_OUTDOOR_COLORS_FALLBACK: dict[str, str] = {
    "paths": "#a89f91", "terrain": "#b5b57a", "pavements": "#7d8590", "sidewalks": "#c3c8cf", "curbs": "#4a4f57", "gutters": "#a0a5ac",
    "buildings": "#e3cfa8", "roofs": "#c8643c", "site_walls": "#8a6244", "fences": "#a8794a",
    "trees": "#2f8f4e", "shrubs": "#8fcf7a", "manholes": "#3b82c4", "markings": "#ffffff", "site_furniture": "#6b7fa3", "other": "#9aa5b1",
}
# Viewer category -> category of config/outdoor_style.yaml (single source of truth for viewer, IFC and DXF).
_VIEWER_STYLE_CATEGORY: dict[str, str] = {
    "terrain": "terrain", "paths": "path", "pavements": "road", "sidewalks": "sidewalk", "curbs": "curb", "gutters": "gutter", "buildings": "building_wall",
    "roofs": "roof", "site_walls": "site_wall", "fences": "fence", "trees": "tree", "shrubs": "shrub",
    "manholes": "manhole", "markings": "marking", "site_furniture": "site_furniture",
}


def _outdoor_colors() -> dict[str, str]:
    """Viewer colours from the shared style file; falls back to the built-in values when it cannot be read."""
    colors = dict(_OUTDOOR_COLORS_FALLBACK)
    try:
        from samcloud.outdoor_model.style import load_outdoor_style
        styles = load_outdoor_style()
        for viewer_key, style_key in _VIEWER_STYLE_CATEGORY.items():
            if style_key in styles:
                colors[viewer_key] = styles[style_key]["hex"]
    except Exception:  # noqa: BLE001 - the viewer must keep working without the style file
        pass
    return colors


# Calm, colour-blind-safe (Okabe-Ito inspired, softened) category colours of the outdoor view.
OUTDOOR_COLORS: dict[str, str] = _outdoor_colors()
_OUTDOOR_CLASSES = frozenset({
    "IfcGeographicElement", "IfcCivilElement", "IfcRailing", "IfcDistributionChamberElement", "IfcAnnotation", "IfcRoof",
})


_INDOOR_ONLY_CLASSES = frozenset({
    "IfcSpace", "IfcDoor", "IfcWindow", "IfcOpeningElement", "IfcFurniture", "IfcSanitaryTerminal",
    "IfcElectricAppliance", "IfcSystemFurnitureElement", "IfcSensor", "IfcAirTerminal", "IfcFireSuppressionTerminal",
})


def _info_text(info: dict[str, Any]) -> str:
    return " ".join(str(info.get(key) or "") for key in ("name", "object_type")).lower()


def _scan_layer(info: dict[str, Any]) -> str | None:
    psets = info.get("psets")
    scan = psets.get("SAMcloud_Scan") if isinstance(psets, dict) else None
    return scan.get("Layer") if isinstance(scan, dict) else None


def outdoor_category_of(info: dict[str, Any]) -> str:
    """Viewer category of one props.json element of a model with outdoor elements: a site category for the surroundings
    and the building hull, the indoor category (``category_of``) for everything inside a storey and for the parts of a
    hull that have one (doors, windows, stairs, columns ...).

    Only elements WITHOUT a storey belong to the site: the storeys of a combined model keep their indoor categories.
    """
    layer = _scan_layer(info)
    site = _site_category_of(info) if not info.get("storey") else "other"
    if site == "other":
        site = category_of(str(info.get("ifc_class") or ""), info.get("predefined_type"), layer)
    if not info.get("storey") and (site in {"furniture", "sanitary", "appliances", "builtins"} or (site == "other" and layer)):
        psets = info.get("psets")
        custom = psets.get("SAMcloud_SiteFurniture") if isinstance(psets, dict) else None
        return "buildings" if isinstance(custom, dict) and "'building_part'" in str(custom.get("Benutzerdefiniert") or "") else "site_furniture"
    return site


def _site_category_of(info: dict[str, Any]) -> str:
    """Site category from ifc_class, name, object_type and predefined_type; ``other`` when it is none."""
    ifc_class = str(info.get("ifc_class") or "")
    kind = str(info.get("predefined_type") or "").upper()
    text = _info_text(info)
    if ifc_class in {"IfcRoof", "IfcChimney"} or (ifc_class == "IfcSlab" and kind == "ROOF"):
        return "roofs"
    if ifc_class in {"IfcWall", "IfcWallStandardCase"}:
        return "site_walls" if "mauer" in text or "site wall" in text else "buildings"
    if ifc_class == "IfcGeographicElement":
        if kind == "TERRAIN" or "terrain" in text or "gelände" in text:
            return "terrain"
        if "baum" in text or "tree" in text:
            return "trees"
        if "busch" in text or "strauch" in text or "shrub" in text or "bush" in text:
            return "shrubs"
        if "rasen" in text or "vegetationsfl" in text or "vegetation area" in text or "lawn" in text:
            return "terrain"  # former lawn is plain terrain (no lawn category any more)
        return "other"
    if ifc_class == "IfcCivilElement":
        if "wasserstein" in text or "gutter" in text:
            return "gutters"
        if "randstein" in text or "curb" in text:
            return "curbs"
        if "trottoir" in text or "sidewalk" in text:
            return "sidewalks"
        if str(info.get("object_type") or "").strip().lower() in {"weg", "path"}:
            return "paths"
        if "strasse" in text or "straße" in text or "weg" in text or "pavement" in text or "road" in text:
            return "pavements"
        return "other"
    if ifc_class == "IfcRailing":
        return "fences"
    if ifc_class == "IfcDistributionChamberElement":
        return "manholes"
    if ifc_class == "IfcAnnotation":
        return "markings"
    return "other"


def is_outdoor(level_key: str | None, data: dict[str, Any]) -> bool:
    """True when props.json contains outdoor elements, or for level "site" without indoor-only classes.

    An outdoor class counts only without a storey: the railing of a staircase does not make a storey outdoor.
    """
    elements = data.get("elements") if isinstance(data, dict) else None
    infos = [info for info in elements.values() if isinstance(info, dict)] if isinstance(elements, dict) else []
    classes = {info.get("ifc_class") for info in infos}
    if any(info.get("ifc_class") in _OUTDOOR_CLASSES and not info.get("storey") for info in infos):
        return True
    return str(level_key or "") == "site" and not classes & _INDOOR_ONLY_CLASSES


def category_index(data: dict[str, Any], outdoor: bool | None = None) -> tuple[dict[str, str], dict[str, int]]:
    """(GlobalId -> category, category -> element count) from a parsed props.json.

    ``outdoor`` None detects outdoor props from their IFC classes; True/False forces the category set.
    """
    if outdoor is None:
        outdoor = is_outdoor(None, data)
    order = VIEWER_CATEGORY_ORDER if outdoor else CATEGORY_ORDER
    by_node: dict[str, str] = {}
    counts: dict[str, int] = {}
    elements = data.get("elements") if isinstance(data, dict) else None
    if isinstance(elements, dict):
        for guid, info in elements.items():
            if not isinstance(info, dict):
                continue
            if outdoor:
                category = outdoor_category_of(info)
            else:
                category = category_of(str(info.get("ifc_class") or ""), info.get("predefined_type"), _scan_layer(info))
            by_node[str(guid)] = category
            counts[category] = counts.get(category, 0) + 1
    return by_node, {key: counts[key] for key in order if key in counts}


def _storey_elevation(info: dict[str, Any]) -> tuple[float | None, float | None]:
    """(StoreyElevation, BBoxMinZ) of one props.json element from ``Raumlot_Location`` (None when absent)."""
    psets = info.get("psets")
    location = psets.get("Raumlot_Location") if isinstance(psets, dict) else None
    if not isinstance(location, dict):
        return None, None
    values = []
    for key in ("StoreyElevation", "BBoxMinZ"):
        value = location.get(key)
        values.append(float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None)
    return values[0], values[1]


def storey_index(data: dict[str, Any]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """(GlobalId -> storey name, storeys) from a parsed props.json.

    ``storeys`` is ``[{"name", "elevation", "count"}]`` ordered by elevation (the median ``StoreyElevation`` of the
    storey's elements, else their lowest ``BBoxMinZ``; storeys without any height come last, by name). Elements
    without a storey (outdoor sites) are not in the map and are never hidden by the storey filter.
    """
    by_node: dict[str, str] = {}
    counts: dict[str, int] = {}
    levels: dict[str, list[float]] = {}
    lows: dict[str, list[float]] = {}
    elements = data.get("elements") if isinstance(data, dict) else None
    if isinstance(elements, dict):
        for guid, info in elements.items():
            if not isinstance(info, dict):
                continue
            storey = info.get("storey")
            if storey is None or str(storey) == "":
                continue
            name = str(storey)
            by_node[str(guid)] = name
            counts[name] = counts.get(name, 0) + 1
            level, low = _storey_elevation(info)
            if level is not None:
                levels.setdefault(name, []).append(level)
            if low is not None:
                lows.setdefault(name, []).append(low)
    storeys: list[dict[str, Any]] = []
    for name, count in counts.items():
        elevation: float | None = None
        if levels.get(name):
            ordered = sorted(levels[name])
            elevation = ordered[len(ordered) // 2]
        elif lows.get(name):
            elevation = min(lows[name])
        storeys.append({"name": name, "elevation": elevation, "count": count})
    storeys.sort(key=lambda item: (item["elevation"] is None, item["elevation"] or 0.0, item["name"]))
    return by_node, storeys


def viewer_config(level_key: str | None, data: dict[str, Any]) -> dict[str, Any]:
    """Everything the IFC viewer card needs: outdoor flag, node->category, counts, hidden-by-default set, colours,
    node->storey and the storey list (see ``storey_index``).

    Spaces/openings/ceilings start hidden. Outdoor: a colour per site category; the indoor categories of a combined
    model keep the colours of the model, as in an indoor view.
    """
    outdoor = is_outdoor(level_key, data)
    by_node, counts = category_index(data, outdoor)
    hidden = {name for name in HIDDEN_BY_DEFAULT if name in counts}
    colors = {name: OUTDOOR_COLORS[name] for name in counts if name in OUTDOOR_COLORS} if outdoor else {}
    storey_by_node, storeys = storey_index(data)
    return {
        "outdoor": outdoor, "by_node": by_node, "counts": counts, "hidden": hidden, "colors": colors,
        "storey_by_node": storey_by_node, "storeys": storeys,
    }


# --------------------------------------------------------------------------------------
# property panel
# --------------------------------------------------------------------------------------

def is_default_pset(name: str) -> bool:
    """Property sets shown without "show all": Pset_*Common / Qto_* (dimensions) and SAMcloud_Scan.

    Internal sets (``Raumlot_*``, ``Lining``, ``Panel``, ``SAMcloud_Frame`` ...) stay behind the toggle.
    """
    return name == "SAMcloud_Scan" or name.startswith("Qto_") or (name.startswith("Pset_") and name.endswith("Common"))


def visible_psets(info: dict[str, Any], show_all: bool = False) -> list[tuple[str, Any]]:
    """(name, values) property sets of one props.json element in file order; filtered unless ``show_all``."""
    psets = info.get("psets") if isinstance(info, dict) else None
    if not isinstance(psets, dict):
        return []
    return [(str(name), values) for name, values in psets.items() if show_all or is_default_pset(str(name))]


def opening_details(info: dict[str, Any]) -> dict[str, Any] | None:
    """Window / door details of one props.json element, or None for every other class.

    Keys (only those that can be determined): ``width``, ``height``, ``sill`` (BRH, parapet height above the
    storey floor), ``head`` (STH, lintel height above the storey floor), ``mullions`` (windows) and
    ``glazed`` (doors; windows only when true) and, for doors with a measured open leaf, ``hinge`` (left / right along the opening axis), ``swing`` (+normal / -normal) and ``leaf_angle`` (degrees).  Sill and head come from the element bounding box relative to the storey elevation.
    """
    if not isinstance(info, dict) or info.get("ifc_class") not in ("IfcWindow", "IfcDoor"):
        return None
    psets = info.get("psets") if isinstance(info.get("psets"), dict) else {}
    window = info.get("ifc_class") == "IfcWindow"
    quantities = psets.get("Qto_WindowBaseQuantities" if window else "Qto_DoorBaseQuantities") or {}
    location = psets.get("Raumlot_Location") or {}
    user = psets.get("Raumlot_User") or {}
    details: dict[str, Any] = {}
    for key, source in (("width", "Width"), ("height", "Height")):
        if isinstance(quantities.get(source), (int, float)):
            details[key] = float(quantities[source])
    floor, low, high = location.get("StoreyElevation"), location.get("BBoxMinZ"), location.get("BBoxMaxZ")
    if all(isinstance(value, (int, float)) for value in (floor, low, high)):
        details["sill"] = max(0.0, float(low) - float(floor))
        details["head"] = float(high) - float(floor)
    if window:
        if isinstance(user.get("MullionCount"), (int, float)):
            details["mullions"] = int(round(float(user["MullionCount"])))
        else:
            panels = sum(1 for name in psets if str(name).startswith("Panel"))
            if panels:
                details["mullions"] = max(panels - 1, 0)
    if "Glazed" in user and (not window or user["Glazed"]):
        details["glazed"] = bool(user["Glazed"])
    if not window:
        if user.get("HingeSide") in ("left", "right"):
            details["hinge"] = str(user["HingeSide"])
        if user.get("SwingNormalSide") in ("+normal", "-normal"):
            details["swing"] = str(user["SwingNormalSide"])
        if isinstance(user.get("LeafOpeningAngleDeg"), (int, float)):
            details["leaf_angle"] = float(user["LeafOpeningAngleDeg"])
    return details
