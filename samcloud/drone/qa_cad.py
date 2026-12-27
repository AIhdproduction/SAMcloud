# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read-only CAD/BIM rule checker for finished outdoor DXF and IFC files.

Every check returns a list of result dicts ``{rule, ok, value, threshold, offenders}``
(offenders capped at 20). Nothing here ever modifies the inspected files.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import ezdxf
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from samcloud.core.paths import CONFIG_DIRECTORY
from samcloud.drone.contracts import load_drone_config

logger = logging.getLogger(__name__)

MAX_OFFENDERS = 20
IDS_PATH = Path(CONFIG_DIRECTORY) / "bim" / "samcloud.ids"

BLOCK_RULES: dict[str, tuple[str, tuple[str, ...]]] = {
    "S-TREE": ("TREE", ("HEIGHT", "CROWN_DIA", "TRUNK_DIA")),
    "S-SHRUB": ("SHRUB", ("HEIGHT",)),
    "S-MANH": ("MANHOLE", ("Z_DECKEL", "TYP")),
}
# Additional blocks that may sit on a block-rule layer (not counted as the main object): trunk circle of a tree.
EXTRA_BLOCKS: dict[str, tuple[str, ...]] = {"S-TREE": ("TREE_STEM", "TREE_CROWN")}
# Owner rule "Busch: Block oder geschlossene Umrisslinie mit HEIGHT": closed outlines are also allowed on these layers.
OUTLINE_ALLOWED_LAYERS = ("S-SHRUB",)
AREA_LAYERS = ("S-PAVE", "S-WALK", "S-PATH", "S-VEG")
TIN_LAYER = "S-TOPO-TIN"
CONTOUR_LAYERS = ("S-TOPO-MAJR", "S-TOPO-MINR")
MAJOR_LAYER = "S-TOPO-MAJR"
CONTOUR_LABEL_LAYER = "S-TOPO-TEXT"
CONTOUR_LABEL_REACH_M = 0.5   # a label belongs to a contour when its anchor lies this close to the line
CURB_LAYER = "S-CURB"
MESH_TYPES = ("3DFACE", "MESH")
CURB_MIN_SEGMENT_M = 0.05
CURB_HEIGHT_KNEE_M = 0.004  # a curb vertex further than this off the chord in height is no collinear vertex
LV95_E = (2_480_000.0, 2_840_000.0)
LV95_N = (1_070_000.0, 1_300_000.0)
MAX_PLACEMENT_DISTANCE_M = 10_000.0

# Keyword tables (lower case, matched against IFC Name / ObjectType prefix) and DXF layers per category.
# Real writer strings (samcloud/bim/core/ifc/outdoor.py): ObjectType Baum / Busch / Vegetationsfläche / Mauer / Zaun /
# Strasse / Trottoir / Weg / Randstein / Markierung; Names "Tree ...", "Shrub ...", "Vegetation area ...", "Site wall ...",
# "Fence ...", "Pavement ...", "Curb ...", "Marking ...", "Manhole ...". Older spellings stay as aliases.
IFC_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "tree": ("baum", "tree"),
    "shrub": ("busch", "shrub", "strauch"),
    "vegetation_area": ("vegetationsfläche", "vegetationsflaeche", "vegetation area", "vegetationsflaeche"),
    "manhole": ("schacht", "kanaldeckel", "manhole"),
    "curb": ("randstein", "curb"),
    "road": ("strasse", "road"),
    "sidewalk": ("trottoir", "sidewalk"),
    "path": ("weg", "path"),
    "site_wall": ("mauer", "site wall"),
    "fence": ("zaun", "fence"),
    "marking": ("markierung", "marking"),
    "gutter": ("wasserstein", "gutter"),
    "stair": ("treppe", "stair"),
}
# IFC classes searched per category (default: IFC_DEFAULT_CLASSES).
IFC_CATEGORY_CLASSES: dict[str, tuple[str, ...]] = {
    "tree": ("IfcGeographicElement",),
    "shrub": ("IfcGeographicElement",),
    "vegetation_area": ("IfcGeographicElement",),
    "site_wall": ("IfcWall",),
    "fence": ("IfcRailing",),
    "marking": ("IfcAnnotation",),
    "manhole": ("IfcDistributionChamberElement",),
    "building": ("IfcBuilding",),
    "window": ("IfcWindow",),
    "door": ("IfcDoor",),
    "stair": ("IfcStair",),
}
IFC_DEFAULT_CLASSES = ("IfcCivilElement", "IfcBuiltElement", "IfcBuildingElementProxy", "IfcDistributionChamberElement", "IfcGeographicElement")
DXF_CATEGORY_LAYERS: dict[str, str] = {
    "tree": "S-TREE", "shrub": "S-SHRUB", "manhole": "S-MANH", "curb": "S-CURB",
    "road": "S-PAVE", "sidewalk": "S-WALK", "path": "S-PATH",
    "building": "S-BLDG", "window": "S-BLDG-WIND", "door": "S-BLDG-DOOR", "site_wall": "S-WALL",
    "fence": "S-FENC", "marking": "S-MARK", "vegetation_area": "S-VEG", "gutter": "S-GUTR",
    "stair": "S-STAIR",
}
PAVEMENT_KINDS = ("road", "sidewalk", "path")


def _result(rule: str, ok: bool, value: Any, threshold: Any, offenders: Iterable[Any] = ()) -> dict[str, Any]:
    return {
        "rule": rule, "ok": bool(ok), "value": value, "threshold": threshold,
        "offenders": [str(o) for o in list(offenders)[:MAX_OFFENDERS]],
    }


def _cfg(config: Mapping[str, Any] | None) -> dict[str, Any]:
    return dict(config) if config is not None else load_drone_config()


# ============================================================================== DXF


def _is_closed(entity) -> bool:
    if entity.dxftype() == "LWPOLYLINE":
        return bool(entity.closed)
    if entity.dxftype() == "POLYLINE":
        return bool(entity.is_closed)
    return False


def _is_polyface(entity) -> bool:
    return entity.dxftype() == "POLYLINE" and bool(entity.is_poly_face_mesh)


def _label(entity) -> str:
    return f"{entity.dxftype()}@{entity.dxf.layer}#{entity.dxf.handle}"


def _entity_points(entity) -> list[tuple[float, float]]:
    kind = entity.dxftype()
    try:
        if kind == "LWPOLYLINE":
            return [(p[0], p[1]) for p in entity.get_points("xy")]
        if kind == "POLYLINE":
            return [(v.dxf.location.x, v.dxf.location.y) for v in entity.vertices]
        if kind in ("INSERT", "CIRCLE", "POINT", "TEXT"):
            attr = "center" if kind == "CIRCLE" else ("location" if kind == "POINT" else "insert")
            loc = getattr(entity.dxf, attr)
            return [(loc.x, loc.y)]
        if kind == "3DFACE":
            return [(v.x, v.y) for v in entity.wcs_vertices()]
        if kind == "SPLINE":
            pts = list(entity.fit_points) or list(entity.control_points)
            return [(p[0], p[1]) for p in pts]
        if kind == "LINE":
            return [(entity.dxf.start.x, entity.dxf.start.y), (entity.dxf.end.x, entity.dxf.end.y)]
    except Exception:  # noqa: BLE001 - exotic entity, skip silently
        return []
    return []


def _polyline_xy(entity) -> np.ndarray:
    return np.asarray(_entity_points(entity), dtype=float).reshape(-1, 2)


def _rule_block_inserts(msp) -> dict[str, Any]:
    offenders: list[str] = []
    counts: dict[str, int] = {}
    for layer, (block, attrs) in BLOCK_RULES.items():
        counts[layer] = 0
        for entity in msp.query(f'*[layer=="{layer}"]'):
            counts[layer] += 1
            if layer in OUTLINE_ALLOWED_LAYERS and entity.dxftype() in ("LWPOLYLINE", "POLYLINE") and _is_closed(entity):
                continue
            if entity.dxftype() == "INSERT" and entity.dxf.name in EXTRA_BLOCKS.get(layer, ()):
                continue
            if entity.dxftype() != "INSERT" or entity.dxf.name != block:
                offenders.append(f"{_label(entity)} not INSERT {block}")
                continue
            tags = {a.dxf.tag.upper() for a in entity.attribs}
            missing = [a for a in attrs if a not in tags]
            if missing:
                offenders.append(f"{_label(entity)} missing attributes {','.join(missing)}")
        for entity in msp.query("INSERT"):
            if entity.dxf.name == block and entity.dxf.layer != layer:
                offenders.append(f"{_label(entity)} block {block} on wrong layer")
    return _result("1_block_inserts", not offenders, counts, "INSERT TREE/SHRUB/MANHOLE with attributes", offenders)


def _rule_area_layers(msp) -> dict[str, Any]:
    offenders: list[str] = []
    n = 0
    for layer in AREA_LAYERS:
        for entity in msp.query(f'*[layer=="{layer}"]'):
            n += 1
            kind = entity.dxftype()
            if kind == "HATCH":
                continue
            if kind in ("LWPOLYLINE", "POLYLINE") and not _is_polyface(entity) and _is_closed(entity):
                continue
            offenders.append(_label(entity))
    return _result("2_area_layers_closed_polylines", not offenders, n, "closed (LW)POLYLINE/HATCH only", offenders)


def _rule_tin(doc, msp, cfg: Mapping[str, Any]) -> dict[str, Any]:
    offenders = [_label(e) for e in msp if (e.dxftype() in MESH_TYPES or _is_polyface(e)) and e.dxf.layer != TIN_LAYER]
    problems = list(offenders)
    state = "absent"
    if TIN_LAYER in doc.layers:
        layer = doc.layers.get(TIN_LAYER)
        frozen = bool(layer.is_frozen())
        off = bool(layer.is_off())
        state = "frozen" if frozen else ("off" if off else "visible")
        if cfg.get("dxf", {}).get("tin_layer_frozen", True) and not (frozen or off):
            problems.append(f"layer {TIN_LAYER} neither frozen nor off")
    return _result("3_tin_only_on_tin_layer_frozen", not problems, {"foreign_meshes": len(offenders), "tin_layer": state},
                   f"meshes only on {TIN_LAYER}; layer frozen/off", problems)


def _rule_contours(msp, cfg: Mapping[str, Any]) -> dict[str, Any]:
    want_spline = bool(cfg.get("dxf", {}).get("spline_contours", True))
    offenders: list[str] = []
    n = 0
    for layer in CONTOUR_LAYERS:
        for entity in msp.query(f'*[layer=="{layer}"]'):
            n += 1
            kind = entity.dxftype()
            ok = kind == "SPLINE" if want_spline else kind in ("SPLINE", "LWPOLYLINE", "POLYLINE")
            if not ok:
                offenders.append(_label(entity))
    return _result("4_contours_spline", not offenders, n, "SPLINE" if want_spline else "SPLINE/POLYLINE", offenders)


def _contour_polyline(entity) -> np.ndarray | None:
    kind = entity.dxftype()
    if kind == "SPLINE":
        points = [(float(p[0]), float(p[1])) for p in entity.flattening(0.1)]
    elif kind == "LWPOLYLINE":
        points = [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
    elif kind == "POLYLINE":
        points = [(float(v.dxf.location[0]), float(v.dxf.location[1])) for v in entity.vertices]
    else:
        return None
    return np.asarray(points, dtype=float) if len(points) >= 2 else None


def _label_anchor(entity) -> tuple[float, float] | None:
    if entity.dxftype() not in ("TEXT", "MTEXT"):
        return None
    point = entity.dxf.align_point if entity.dxftype() == "TEXT" and entity.dxf.hasattr("align_point") else entity.dxf.insert
    return float(point[0]), float(point[1])


def _rule_contour_labels(msp, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Every major contour longer than ``dxf.contour_label_spacing_m`` carries at least one height label (S-TOPO-TEXT)."""
    spacing = float(cfg.get("dxf", {}).get("contour_label_spacing_m", 10.0))
    lines: list[tuple[str, Any]] = []
    for entity in msp.query(f'*[layer=="{MAJOR_LAYER}"]'):
        xy = _contour_polyline(entity)
        if xy is not None and len(xy) >= 2:
            from shapely.geometry import LineString

            line = LineString(xy)
            if line.length > spacing:
                lines.append((_label(entity), line))
    anchors = [a for a in (_label_anchor(e) for e in msp.query(f'*[layer=="{CONTOUR_LABEL_LAYER}"]')) if a is not None]
    offenders: list[str] = []
    if lines:
        import shapely

        points = shapely.points(np.asarray(anchors, dtype=float).reshape(-1, 2)) if anchors else np.empty(0, dtype=object)
        tree = shapely.STRtree(points) if len(points) else None
        for name, line in lines:
            if tree is None or not len(tree.query(line, predicate="dwithin", distance=CONTOUR_LABEL_REACH_M)):
                offenders.append(name)
    return _result("15_contours_labelled", not offenders, {"major_lines_over_spacing": len(lines), "labels": len(anchors)},
                   f"every major contour longer than {spacing:g} m has a label", offenders)


def _curb_polylines(msp) -> list[tuple[str, np.ndarray, np.ndarray | None]]:
    """``(label, xy, z)`` of every curb line; ``z`` None for an LWPOLYLINE (one height)."""
    out = []
    for entity in msp.query(f'*[layer=="{CURB_LAYER}"]'):
        if entity.dxftype() in ("LWPOLYLINE", "POLYLINE") and not _is_polyface(entity):
            z = np.array([float(v.dxf.location.z) for v in entity.vertices]) if entity.dxftype() == "POLYLINE" else None
            out.append((_label(entity), _polyline_xy(entity), z))
    return out


def _collinear_triples(xy: np.ndarray, tol: float) -> list[tuple[int, float, float]]:
    """Return (middle index, length a-b, length b-c) of every near-collinear consecutive triple."""
    found = []
    for i in range(1, len(xy) - 1):
        a, b, c = xy[i - 1], xy[i], xy[i + 1]
        chord = c - a
        length = float(np.hypot(*chord))
        dist = float(np.hypot(*(b - a))) if length < 1e-12 else abs(chord[0] * (b - a)[1] - chord[1] * (b - a)[0]) / length
        if dist <= tol:
            found.append((i, float(np.hypot(*(b - a))), float(np.hypot(*(c - b)))))
    return found


def _without_height_knees(xy: np.ndarray, z: np.ndarray | None, tol: float) -> tuple[np.ndarray, list[tuple[int, float]]]:
    """The line without the vertices it needs only for a bend in height, and these: ``(xy, [(index, shorter segment)])``.

    A vertex is one when it lies on the chord of its neighbours in plan (``tol``) but more than ``CURB_HEIGHT_KNEE_M`` off
    it in height. A line without such a bend (every LWPOLYLINE) comes back unchanged.
    """
    if z is None or len(xy) < 3:
        return xy, []
    before, after = np.hypot(*(xy[1:-1] - xy[:-2]).T), np.hypot(*(xy[2:] - xy[1:-1]).T)
    share = before / np.maximum(before + after, 1e-12)
    bends = set((np.flatnonzero(np.abs(z[1:-1] - z[:-2] - share * (z[2:] - z[:-2])) > CURB_HEIGHT_KNEE_M) + 1).tolist())
    left, knees = list(range(len(xy))), []
    while bends:  # the best aligned first, so that a real corner between two of them is judged on the plan course alone
        best = None
        for k in range(1, len(left) - 1):
            if left[k] in bends:
                found = _collinear_triples(xy[left[k - 1:k + 2]], tol)
                if found:
                    a, b, cc = xy[left[k - 1:k + 2]]
                    dev = abs((cc - a)[0] * (b - a)[1] - (cc - a)[1] * (b - a)[0]) / max(float(np.hypot(*(cc - a))), 1e-12)
                    if best is None or dev < best[0]:
                        best = (dev, k)
        if best is None:
            break
        i = left.pop(best[1])
        bends.discard(i)
        knees.append((i, float(min(before[i - 1], after[i - 1]))))
    return xy[left], knees


def _rules_curb(msp, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    tol = float(cfg.get("curb", {}).get("dp_tolerance_m", 0.015))
    triples = 0
    collinear = 0
    off_col: list[str] = []
    off_dense: list[str] = []
    for label, full, z in _curb_polylines(msp):
        xy, knees = _without_height_knees(full, z, tol)  # a vertex is superfluous only when it lies on the chord in height too
        found = _collinear_triples(xy, tol)
        triples += max(len(full) - 2, 0)
        collinear += len(found)
        if found:
            off_col.append(f"{label}: {len(found)} collinear vertices")
        short = [f for f in found if min(f[1], f[2]) < CURB_MIN_SEGMENT_M] + [k for k in knees if k[1] < CURB_MIN_SEGMENT_M]
        if short:
            off_dense.append(f"{label}: {len(short)} segments < {CURB_MIN_SEGMENT_M} m")
    share = collinear / triples if triples else 0.0
    return [
        _result("5_curb_collinear_share", collinear == 0, round(share, 4), 0.0, off_col),
        _result("5_curb_vertex_density", not off_dense, len(off_dense), f"<1 vertex per {CURB_MIN_SEGMENT_M} m", off_dense),
    ]


def _rule_coordinates(doc, msp, cfg: Mapping[str, Any]) -> dict[str, Any]:
    local = bool(cfg.get("dxf", {}).get("local_origin", False))
    if local:
        base = doc.header.get("$INSBASE", (0.0, 0.0, 0.0))
        ok = any(abs(float(v)) > 0.0 for v in base)
        return _result("6_coordinates_plausible", ok, [float(v) for v in base], "$INSBASE set (local origin)",
                       [] if ok else ["$INSBASE is zero"])
    offenders: list[str] = []
    n = 0
    for entity in msp:
        for x, y in _entity_points(entity):
            n += 1
            if not (LV95_E[0] <= x <= LV95_E[1] and LV95_N[0] <= y <= LV95_N[1]):
                offenders.append(f"{_label(entity)} at ({x:.2f}, {y:.2f})")
                break
    return _result("6_coordinates_plausible", not offenders, n, f"LV95 E{LV95_E} N{LV95_N}", offenders)


def check_dxf(path, config: Mapping[str, Any] | None = None, *, local: bool = False) -> list[dict[str, Any]]:
    """Check a DXF file against rules 1-6 (blocks, area layers, TIN, contours, curbs, coordinates)."""
    cfg = _cfg(config)
    doc = ezdxf.readfile(str(path))
    msp = doc.modelspace()
    results = [_rule_block_inserts(msp), _rule_area_layers(msp), _rule_tin(doc, msp, cfg), _rule_contours(msp, cfg)]
    results.extend(_rules_curb(msp, cfg))
    if local:
        results.append(_result("6_coordinates_plausible", True, {"skipped": "LOCAL coordinates have no LV95 bounds"}, "not applicable"))
    else:
        results.append(_rule_coordinates(doc, msp, cfg))
    results.append(_rule_contour_labels(msp, cfg))
    return results


# ============================================================================== IFC


def _text_matches(element, keywords: Sequence[str]) -> bool:
    for text in (getattr(element, "Name", None), getattr(element, "ObjectType", None)):
        if not text:
            continue
        low = str(text).strip().lower()
        for kw in keywords:
            if low.startswith(kw) and (len(low) == len(kw) or not low[len(kw)].isalpha()):
                return True
    return False


def _elements(ifc, ifc_class: str, category: str | None = None) -> list[Any]:
    try:
        items = ifc.by_type(ifc_class)
    except RuntimeError:
        return []
    if category is None:
        return list(items)
    return [e for e in items if _text_matches(e, IFC_CATEGORY_KEYWORDS[category])]


def _terrain_elements(ifc) -> list[Any]:
    out = []
    for e in _elements(ifc, "IfcGeographicElement"):
        if str(getattr(e, "PredefinedType", "") or "").upper() == "TERRAIN" or _text_matches(e, ("terrain", "gelaende", "gelände")):
            out.append(e)
    return out


def _tree_elements(ifc) -> list[Any]:
    terrain = {e.id() for e in _terrain_elements(ifc)}
    return [e for e in _elements(ifc, "IfcGeographicElement", "tree") if e.id() not in terrain]


def _body_items(element) -> list[Any]:
    """Flat list of representation items of the Body representation (mapped items resolved)."""
    items: list[Any] = []

    def walk(rep) -> None:
        for item in rep.Items or []:
            if item.is_a("IfcMappedItem"):
                walk(item.MappingSource.MappedRepresentation)
            else:
                items.append(item)

    shape = getattr(element, "Representation", None)
    if shape is None:
        return items
    for rep in shape.Representations or []:
        if rep.RepresentationIdentifier in (None, "Body"):
            walk(rep)
    return items


def _item_triangles(item) -> int:
    if item.is_a("IfcTriangulatedFaceSet"):
        return len(item.CoordIndex or [])
    if item.is_a("IfcPolygonalFaceSet"):
        return sum(max(len(f.CoordIndex) - 2, 0) for f in item.Faces or [])
    if item.is_a("IfcFaceBasedSurfaceModel") or item.is_a("IfcShellBasedSurfaceModel") or item.is_a("IfcFacetedBrep"):
        return _geom_triangles(item)
    return 0


def _geom_triangles(item) -> int:
    try:
        import ifcopenshell.geom as geom
        shape = geom.create_shape(geom.settings(), item)
        return len(shape.geometry.faces) // 3
    except Exception:  # noqa: BLE001
        return 0


_MESH_MEMO: contextvars.ContextVar[dict | None] = contextvars.ContextVar("qa_cad_mesh_memo", default=None)


@contextlib.contextmanager
def shared_geometry():
    """Share the world meshes between the rules of ONE IFC file: inside this context ``_world_mesh`` triangulates each
    element (and opening mode) once, not once per rule (the terrain alone was rebuilt by 4+ rules, ~30 s on a site).
    Re-entrant: an outer context keeps its memo.  Results are identical (the memo returns copies of the same arrays)."""
    if _MESH_MEMO.get() is not None:
        yield
        return
    token = _MESH_MEMO.set({})
    try:
        yield
    finally:
        _MESH_MEMO.reset(token)


def _world_mesh(element, *, subtract_openings: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
    """Triangulated geometry of an element in world coordinates (verts N x 3, faces M x 3).

    ``subtract_openings=False`` skips the boolean subtraction of the element's openings (a wall with 150 windows takes
    seconds with it, ~0.1 s without).  Inside :func:`shared_geometry` the result is memoised per element."""
    memo = _MESH_MEMO.get()
    if memo is None:
        return _build_world_mesh(element, subtract_openings=subtract_openings)
    key = (element.id(), bool(subtract_openings))
    if key not in memo:
        memo[key] = _build_world_mesh(element, subtract_openings=subtract_openings)
    mesh = memo[key]
    return None if mesh is None else (mesh[0].copy(), mesh[1].copy())


def _build_world_mesh(element, *, subtract_openings: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        import ifcopenshell.geom as geom
        settings = geom.settings()
        settings.set("use-world-coords", True)
        if not subtract_openings:
            settings.set("disable-opening-subtractions", True)
        shape = geom.create_shape(settings, element)
        verts = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3)
        faces = np.asarray(shape.geometry.faces, dtype=int).reshape(-1, 3)
        if len(faces) == 0:
            return None
        return verts, faces
    except Exception as error:  # noqa: BLE001
        logger.debug("no geometry for %s: %s", element, error)
        return None


def _is_closed_mesh(verts: np.ndarray, faces: np.ndarray) -> bool:
    keys = {}
    ids = [keys.setdefault(tuple(np.round(v, 5)), len(keys)) for v in verts]
    edges: dict[tuple[int, int], int] = {}
    for tri in faces:
        a, b, c = (ids[i] for i in tri)
        if len({a, b, c}) < 3:
            continue
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(u, v), max(u, v))
            edges[key] = edges.get(key, 0) + 1
    return bool(edges) and all(count == 2 for count in edges.values())


def _label_ifc(element) -> str:
    return f"{element.is_a()}#{element.id()}:{getattr(element, 'Name', None)}"


def _rule_trees(ifc, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Rule 7: a tree body (trunk + crown) stays a light CAD mesh.  A stylised crown (3 rings, 72 triangles) + trunk (44) must
    fit ``max``; a crown measured from its points (``Herkunft_crown_profile`` = measured, 4 rings = 96 triangles) + trunk
    fits ``max_measured`` (140 = 44 + 96): the extra ring is what lets the crown follow its points."""
    from ifcopenshell.util.element import get_psets
    budget = cfg.get("vegetation", {}).get("crown_triangles", {"min": 60, "max": 120})
    lo, hi = int(budget["min"]), int(budget["max"])
    hi_measured = max(int(budget.get("max_measured", 140)), hi)
    offenders, counts = [], []
    for tree in _tree_elements(ifc):
        n = sum(_item_triangles(i) for i in _body_items(tree) if not i.is_a("IfcExtrudedAreaSolid"))
        counts.append(n)
        measured = str(get_psets(tree).get("SAMcloud_Herkunft", {}).get("Herkunft_crown_profile", "")).lower() == "measured"
        if not lo <= n <= (hi_measured if measured else hi):
            offenders.append(f"{_label_ifc(tree)}: {n} crown triangles")
    return _result("7_tree_crown_triangles", not offenders, {"trees": len(counts), "min": min(counts, default=None),
                   "max": max(counts, default=None)}, {"min": lo, "max": hi, "max_measured": hi_measured}, offenders)


def _rule_curbs(ifc) -> dict[str, Any]:
    allowed = ("IfcExtrudedAreaSolid", "IfcFixedReferenceSweptAreaSolid")
    offenders = []
    curbs = _elements(ifc, "IfcCivilElement", "curb")
    for curb in curbs:
        bad = sorted({i.is_a() for i in _body_items(curb) if not any(i.is_a(a) for a in allowed)})
        if bad:
            offenders.append(f"{_label_ifc(curb)}: {','.join(bad)}")
    return _result("8_curb_body_types", not offenders, len(curbs), "IfcExtrudedAreaSolid / IfcFixedReferenceSweptAreaSolid", offenders)


def _pavements(ifc) -> list[Any]:
    out: list[Any] = []
    for kind in PAVEMENT_KINDS:
        out.extend(_elements(ifc, "IfcCivilElement", kind))
    return out


PAVEMENT_THICKNESS_TOLERANCE_M = 1e-4
SITE_WALL_SKIP_M = 0.05


def _site_wall_geometry(ifc):
    """Union of the XY triangles of every site-wall body (None without site walls).

    Terrain joints under a wall body are hidden by the wall and the TIN is undefined there, so the flush rules
    18 and 19 do not evaluate samples within ``SITE_WALL_SKIP_M`` of it (like step faces in rule 18).
    """
    walls = []
    for wall in _elements(ifc, "IfcWall", "site_wall"):
        mesh = _world_mesh(wall)
        if mesh is None:
            continue
        verts, faces = mesh
        triangles = [poly for poly in (Polygon(verts[face][:, :2]) for face in faces) if poly.is_valid and poly.area > 1e-8]
        if triangles:
            walls.append(unary_union(triangles))
    return unary_union(walls) if walls else None


def _rule_pavement_thickness(ifc, cfg: Mapping[str, Any]) -> dict[str, Any]:
    min_t = float(cfg.get("pavement", {}).get("min_thickness_m", 0.10))
    offenders, thicknesses = [], []
    for element in _pavements(ifc):
        mesh = _world_mesh(element)
        if mesh is None:
            offenders.append(f"{_label_ifc(element)}: no geometry")
            continue
        verts, faces = mesh
        thickness = float(verts[:, 2].max() - verts[:, 2].min())
        thicknesses.append(thickness)
        closed = _is_closed_mesh(verts, faces)
        if thickness < min_t - PAVEMENT_THICKNESS_TOLERANCE_M or not closed:  # an exactly min_t thick slab measures 0.0999999
            offenders.append(f"{_label_ifc(element)}: thickness {thickness:.3f} m, closed={closed}")
    return _result("9_pavement_closed_thickness", not offenders,
                   {"pavements": len(thicknesses), "min_thickness": min(thicknesses, default=None)}, f">= {min_t} m, closed", offenders)


def _footprint_from_mesh(verts: np.ndarray, faces: np.ndarray):
    tris = []
    for tri in faces:
        p = verts[tri][:, :2]
        poly = Polygon(p)
        if poly.is_valid and poly.area > 1e-9:
            tris.append(poly)
    return unary_union(tris) if tris else None


def _triangle_stats(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    la, lb, lc = np.linalg.norm(b - c, axis=1), np.linalg.norm(a - c, axis=1), np.linalg.norm(a - b, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        angs = []
        for opp, s1, s2 in ((la, lb, lc), (lb, la, lc), (lc, la, lb)):
            cosv = np.clip((s1**2 + s2**2 - opp**2) / (2 * s1 * s2), -1.0, 1.0)
            angs.append(np.degrees(np.arccos(cosv)))
    min_angle = np.nan_to_num(np.min(np.stack(angs), axis=0), nan=0.0)
    return area, min_angle


def _step_faces(verts: np.ndarray, faces: np.ndarray, max_width_m: float = 0.02, min_slope_deg: float = 60.0) -> np.ndarray:
    """Triangles that are a step face: steeper than ``min_slope_deg`` and at most ``max_width_m`` wide in plan."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    normal = np.cross(b - a, c - a)
    norm = np.maximum(np.linalg.norm(normal, axis=1), 1e-18)
    steep = np.abs(normal[:, 2]) / norm < np.cos(np.radians(min_slope_deg))
    plan_area2 = np.abs(normal[:, 2])
    longest = np.max(np.linalg.norm(np.stack((b - c, a - c, a - b))[:, :, :2], axis=2), axis=0)
    width = plan_area2 / np.maximum(longest, 1e-12)      # smallest altitude of the plan triangle
    return steep & (width <= max_width_m)


def _rule_terrain(ifc, pavement_footprints) -> dict[str, Any]:
    terrains = _terrain_elements(ifc)
    meshes = [m for m in (_world_mesh(t) for t in terrains) if m is not None]
    if not meshes:
        return _result("10_terrain_no_pavement_overlap_no_degenerate", False, "no terrain mesh", "TERRAIN mesh present", ["no IfcGeographicElement TERRAIN"])
    footprints: list[Any] = list(pavement_footprints) if pavement_footprints is not None else []
    if pavement_footprints is None:
        for element in _pavements(ifc):
            mesh = _world_mesh(element)
            fp = _footprint_from_mesh(*mesh) if mesh else None
            if fp is not None:
                footprints.append(fp)
    union = unary_union([f for f in footprints if f is not None and not f.is_empty]) if footprints else None
    from shapely import contains_xy
    offenders, inside, degenerate, total = [], 0, 0, 0
    for verts, faces in meshes:
        area, min_angle = _triangle_stats(verts, faces)
        centroids = verts[faces].mean(axis=1)
        mask_in = contains_xy(union, centroids[:, 0], centroids[:, 1]) if union is not None else np.zeros(len(faces), bool)
        mask_in &= ~_step_faces(verts, faces)   # vertical 1 cm faces of a step (samcloud/terrain/steps.py) belong to the edge, not to terrain
        mask_deg = (area < 1e-6) | (min_angle < 1.0)
        total += len(faces)
        inside += int(mask_in.sum())
        degenerate += int(mask_deg.sum())
        for idx in np.flatnonzero(mask_in)[:10]:
            offenders.append(f"triangle {idx} centroid inside pavement ({centroids[idx][0]:.2f}, {centroids[idx][1]:.2f})")
        for idx in np.flatnonzero(mask_deg)[:10]:
            offenders.append(f"triangle {idx} degenerate (area {area[idx]:.2e}, min angle {min_angle[idx]:.2f})")
    return _result("10_terrain_no_pavement_overlap_no_degenerate", inside == 0 and degenerate == 0,
                   {"triangles": total, "inside_pavement": inside, "degenerate": degenerate},
                   "0 inside, 0 with area<1e-6 m2 or angle<1 deg", offenders)


def _surface_sampler(verts: np.ndarray, faces: np.ndarray):
    """``f(xy) -> highest z of the mesh surface at xy`` (NaN where no triangle covers the point)."""
    import shapely

    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    tree = shapely.STRtree(shapely.polygons(verts[faces][:, :, :2])) if len(faces) else None

    def sample(xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = np.full(len(xy), -np.inf)
        if tree is None or not len(xy):
            return np.full(len(xy), np.nan)
        pidx, tidx = tree.query(shapely.points(xy), predicate="intersects")
        v0, v1, v2 = a[tidx], b[tidx], c[tidx]
        p = xy[pidx]
        den = (v1[:, 1] - v2[:, 1]) * (v0[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (v0[:, 1] - v2[:, 1])
        ok = np.abs(den) > 1e-18
        den = np.where(ok, den, 1.0)
        w0 = ((v1[:, 1] - v2[:, 1]) * (p[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (p[:, 1] - v2[:, 1])) / den
        w1 = ((v2[:, 1] - v0[:, 1]) * (p[:, 0] - v2[:, 0]) + (v0[:, 0] - v2[:, 0]) * (p[:, 1] - v2[:, 1])) / den
        z = w0 * v0[:, 2] + w1 * v1[:, 2] + (1.0 - w0 - w1) * v2[:, 2]
        np.maximum.at(out, pidx[ok], z[ok])
        out[~np.isfinite(out)] = np.nan
        return out

    return sample


def _rule_flush(ifc, cfg: Mapping[str, Any], spacing: float = 1.0, nudge: float = 0.005, inside: float = 0.03, max_bad_share: float = 0.03, max_lip: float = 0.10) -> dict[str, Any]:
    """Rule 18: along every pavement outline the terrain edge is flush with the pavement surface next to it (no lip; step faces excluded)."""
    import shapely
    from shapely.geometry.polygon import orient

    tol = float(cfg.get("terrain", {}).get("flush", {}).get("qa_tol_m", 0.01))
    terrains = [m for m in (_world_mesh(t) for t in _terrain_elements(ifc)) if m is not None]
    if not terrains:
        return _result("18_terrain_flush_at_pavement", False, "no terrain mesh", "TERRAIN mesh present", ["no terrain"])
    verts = np.vstack([v for v, _ in terrains])
    faces = np.vstack([f + sum(len(t[0]) for t in terrains[:i]) for i, (_, f) in enumerate(terrains)])
    step = _step_faces(verts, faces)
    terrain_at = _surface_sampler(verts, faces[~step])
    step_geom = unary_union([Polygon(verts[f][:, :2]) for f in faces[step] if Polygon(verts[f][:, :2]).area > 0]) if step.any() else None
    wall_geom = _site_wall_geometry(ifc)
    diffs: list[float] = []
    offenders: list[str] = []
    for element in _pavements(ifc):
        mesh = _world_mesh(element)
        if mesh is None:
            continue
        pv, pf = mesh
        a, b, c_ = pv[pf[:, 0]], pv[pf[:, 1]], pv[pf[:, 2]]
        normal = np.cross(b - a, c_ - a)
        top = pf[normal[:, 2] > 0.5 * np.maximum(np.linalg.norm(normal, axis=1), 1e-18)]
        footprint = _footprint_from_mesh(pv, pf)
        if footprint is None or not len(top):
            continue
        pavement_at = _surface_sampler(pv, top)
        for polygon in getattr(footprint, "geoms", [footprint]):
            polygon = orient(polygon, 1.0)
            for ring in (polygon.exterior, *polygon.interiors):
                length = ring.length
                if length < 0.5:
                    continue
                arcs = np.arange(0.5 * spacing, length, spacing)
                on = np.asarray([ring.interpolate(float(d)).coords[0][:2] for d in arcs])
                ahead = np.asarray([ring.interpolate(min(float(d) + 0.05, length)).coords[0][:2] for d in arcs])
                tangent = ahead - on
                norm = np.maximum(np.linalg.norm(tangent, axis=1), 1e-12)
                left = np.column_stack((-tangent[:, 1], tangent[:, 0])) / norm[:, None]   # inside of the oriented ring
                zp, zt = pavement_at(on + inside * left), terrain_at(on - nudge * left)   # pavement surface 3 cm in, terrain at the edge
                keep = np.isfinite(zp) & np.isfinite(zt)
                if step_geom is not None and keep.any():
                    keep &= ~np.asarray(shapely.dwithin(shapely.points(on[:, 0], on[:, 1]), step_geom, 0.05), dtype=bool)
                if wall_geom is not None and keep.any():
                    keep &= ~np.asarray(shapely.dwithin(shapely.points(on[:, 0], on[:, 1]), wall_geom, SITE_WALL_SKIP_M), dtype=bool)
                for point, dz in zip(on[keep], (zt - zp)[keep]):
                    diffs.append(float(dz))
                    if abs(dz) > tol and len(offenders) < MAX_OFFENDERS:
                        offenders.append(f"{_label_ifc(element)} at ({point[0]:.2f}, {point[1]:.2f}): terrain - pavement = {dz * 100:+.1f} cm")
    values = np.abs(np.asarray(diffs))
    bad = int((values > tol).sum())
    summary = {"samples": len(diffs), "over_tolerance": bad,
               "max_lip_m": round(float(values.max()), 4) if len(values) else 0.0,
               "p95_m": round(float(np.percentile(values, 95)), 4) if len(values) else 0.0}
    ok = bad <= max_bad_share * max(len(diffs), 1) and (not len(values) or float(values.max()) <= max_lip)
    return _result("18_terrain_flush_at_pavement", ok, summary,
                   f"|terrain - pavement edge| <= {tol} m on 97 % of the outline samples, never above {max_lip} m; "
                   "joints under step faces and site-wall bodies are not evaluated", offenders)


def _rule_georef(ifc, local: bool = False) -> dict[str, Any]:
    import ifcopenshell.util.placement as placement
    import ifcopenshell.util.unit as unit
    problems: list[str] = []
    conv = ifc.by_type("IfcMapConversion") if "IFC4" in ifc.schema else []
    if not local and not conv:
        problems.append("IfcMapConversion missing")
    crs_ok = False
    for crs in ifc.by_type("IfcProjectedCRS") if "IFC4" in ifc.schema else []:
        crs_ok = crs_ok or "2056" in str(crs.Name or "")
    if not local and not crs_ok:
        problems.append("IfcProjectedCRS name does not contain 2056")
    scale = unit.calculate_unit_scale(ifc)
    far = 0
    max_dist = 0.0
    for product in ifc.by_type("IfcProduct"):
        if getattr(product, "ObjectPlacement", None) is None:
            continue
        m = placement.get_local_placement(product.ObjectPlacement)
        dist = float(np.hypot(m[0][3], m[1][3])) * scale
        max_dist = max(max_dist, dist)
        if dist > MAX_PLACEMENT_DISTANCE_M:
            far += 1
            problems.append(f"{_label_ifc(product)} placed {dist:.0f} m from origin")
    if local:
        if conv or ("IFC4" in ifc.schema and ifc.by_type("IfcProjectedCRS")):
            problems.append("unexpected map reference on local IFC")
        return _result("11_georeferencing", not problems,
                       {"skipped": "LOCAL coordinates have no LV95 reference", "max_placement_m": round(max_dist, 1)},
                       "local IFC with placements < 10 km", problems)
    return _result("11_georeferencing", not problems, {"map_conversion": bool(conv), "crs_2056": crs_ok, "max_placement_m": round(max_dist, 1)},
                   "IfcMapConversion, EPSG 2056, placements < 10 km", problems)


class _TerrainSampler:
    """Heights of a triangulated terrain at XY positions (barycentric interpolation)."""

    def __init__(self, meshes: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self.tris = np.concatenate([v[f] for v, f in meshes]) if meshes else np.zeros((0, 3, 3))

    def height(self, x: float, y: float) -> float | None:
        if len(self.tris) == 0:
            return None
        t = self.tris
        x0, y0 = t[:, 0, 0], t[:, 0, 1]
        d1x, d1y = t[:, 1, 0] - x0, t[:, 1, 1] - y0
        d2x, d2y = t[:, 2, 0] - x0, t[:, 2, 1] - y0
        den = d1x * d2y - d2x * d1y
        with np.errstate(divide="ignore", invalid="ignore"):
            u = ((x - x0) * d2y - d2x * (y - y0)) / den
            v = (d1x * (y - y0) - (x - x0) * d1y) / den
        hit = np.flatnonzero((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & np.isfinite(u))
        if len(hit) == 0:
            return None
        i = hit[0]
        return float(t[i, 0, 2] + u[i] * (t[i, 1, 2] - t[i, 0, 2]) + v[i] * (t[i, 2, 2] - t[i, 0, 2]))


def _host_wall(opening) -> Any | None:
    for rel in getattr(opening, "VoidsElements", None) or []:
        wall = rel.RelatingBuildingElement
        if wall is not None and wall.is_a("IfcWall"):
            return wall
        if wall is not None:
            return wall
    return None


_BOTTOM_EPS_M = 1e-6


def _plain_mesh(wall, plains: dict[int, Any] | None):
    """The unsubtracted world mesh of a wall, once per wall when ``plains`` (a per-rule cache) is given."""
    if plains is None:
        return _world_mesh(wall, subtract_openings=False)
    key = int(wall.id())
    if key not in plains:
        plains[key] = _world_mesh(wall, subtract_openings=False)
    return plains[key]


def _wall_bottom(wall, cache: dict[int, float | None], plains: dict[int, Any] | None = None) -> float | None:
    """Lowest z of a wall's world geometry WITH its openings subtracted (as ``_world_mesh(wall)``), cached per wall.

    The boolean subtraction of many openings is the expensive part (seconds per wall, it ran once per window before).
    Subtracting openings only removes material, so the lowest z can only change where an opening reaches down to the
    bottom of the unsubtracted body; when no opening of the wall does, the cheap unsubtracted bottom is the same value.
    Otherwise (or when an opening has no geometry) the full subtracted mesh decides."""
    key = int(wall.id())
    if key in cache:
        return cache[key]
    value: float | None = None
    decided = False
    plain = _plain_mesh(wall, plains)
    if plain is not None:
        bottom = float(plain[0][:, 2].min())
        reaches = False
        for rel in getattr(wall, "HasOpenings", None) or []:
            opening = getattr(rel, "RelatedOpeningElement", None)
            mesh = _world_mesh(opening, subtract_openings=False) if opening is not None else None
            if mesh is None or float(mesh[0][:, 2].min()) <= bottom + _BOTTOM_EPS_M:
                reaches = True
                break
        if not reaches:
            value, decided = bottom, True
    if not decided:
        full = _world_mesh(wall)
        value = float(full[0][:, 2].min()) if full else None
    cache[key] = value
    return value


def _local_host_bottom(wall, door_vertices, cache: dict[int, Any], plains: dict[int, Any] | None = None) -> float | None:
    """The host wall's bottom at a door (:func:`samcloud.outdoor_model.buildings.local_wall_bottom` on the wall mesh
    vertices, along the door's own horizontal axis); None without a usable wall mesh."""
    key = int(wall.id())
    if key not in cache:
        plain = _plain_mesh(wall, plains)
        cache[key] = None if plain is None else (np.asarray(plain[0], dtype=float), np.asarray(plain[1], dtype=np.int64))
    mesh = cache[key]
    if mesh is None or not len(mesh[0]):
        return None
    points, faces = mesh
    xy = np.asarray(door_vertices, dtype=float)[:, :2]
    centre = xy.mean(axis=0)
    direction = None
    if len(xy) >= 3:
        _s, _v, vt = np.linalg.svd(xy - centre, full_matrices=False)
        direction = vt[0]  # the door's width axis = along the facade
    try:
        from samcloud.outdoor_model.buildings import local_wall_bottom
    except Exception:  # noqa: BLE001 - outdoor model unavailable: no local reference
        return None
    return local_wall_bottom(points, centre, direction, faces=faces)


def _rule_openings(ifc, cfg: Mapping[str, Any]) -> dict[str, Any]:
    tol = float(cfg.get("openings", {}).get("door_bottom_tolerance_m", 0.20))
    min_sill = float(cfg.get("openings", {}).get("window_min_sill_m", 0.40))
    sampler = _TerrainSampler([m for m in (_world_mesh(t) for t in _terrain_elements(ifc)) if m is not None])
    wall_bottoms: dict[int, float | None] = {}
    wall_points: dict[int, Any] = {}
    plains: dict[int, Any] = {}
    offenders: list[str] = []
    n_doors = n_windows = 0
    for element in _elements(ifc, "IfcDoor") + _elements(ifc, "IfcWindow"):
        is_door = element.is_a("IfcDoor")
        n_doors += is_door
        n_windows += not is_door
        fills = [r.RelatingOpeningElement for r in getattr(element, "FillsVoids", None) or []]
        host = None
        for opening in fills:
            host = host or _host_wall(opening)
        if not fills:
            offenders.append(f"{_label_ifc(element)}: fills no IfcOpeningElement")
        elif host is None:
            offenders.append(f"{_label_ifc(element)}: opening voids no wall")
        mesh = _world_mesh(element)
        if mesh is None:
            offenders.append(f"{_label_ifc(element)}: no geometry")
            continue
        verts = mesh[0]
        bottom = float(verts[:, 2].min())
        cx, cy = float(verts[:, 0].mean()), float(verts[:, 1].mean())
        ground = sampler.height(cx, cy)
        if ground is None and host is not None and is_door:
            # The terrain ends at the walls, so the ground at a door is the host wall's terrain-following bottom AT the
            # door (local), not the lowest point of the whole wall (a building on a slope gave doors "+4.8 m")
            ground = _local_host_bottom(host, verts, wall_points, plains)
        if ground is None and host is not None:
            ground = _wall_bottom(host, wall_bottoms, plains)
        if ground is None:
            offenders.append(f"{_label_ifc(element)}: no ground reference")
            continue
        if is_door and abs(bottom - ground) > tol:
            offenders.append(f"{_label_ifc(element)}: bottom {bottom - ground:+.2f} m vs ground (tol {tol})")
        if not is_door and bottom - ground < min_sill:
            offenders.append(f"{_label_ifc(element)}: sill {bottom - ground:.2f} m < {min_sill}")
    return _result("12_openings", not offenders, {"doors": n_doors, "windows": n_windows},
                   f"door bottom within {tol} m of ground, sill >= {min_sill} m, filled voids in walls", offenders)


def _rule_ids(ifc, ids_path: Path = IDS_PATH) -> dict[str, Any]:
    try:
        from ifctester import ids as ifc_ids
        from ifctester import reporter as ids_reporter
        document = ifc_ids.open(str(ids_path), validate=True)
        document.validate(ifc)
        report = ids_reporter.Json(document).report()
    except Exception as error:  # noqa: BLE001
        return _result("13_ids", False, f"IDS check failed: {error}", "IDS pass", [str(error)])
    passed = failed = 0
    offenders: list[str] = []
    for spec in report["specifications"]:
        failed += int(spec["total_applicable_fail"])
        passed += int(spec["total_applicable"]) - int(spec["total_applicable_fail"])
        if spec["total_applicable_fail"]:
            offenders.append(f"{spec['name']}: {spec['total_applicable_fail']} of {spec['total_applicable']} failed")
    return _result("13_ids", failed == 0, {"pass": passed, "fail": failed}, "0 failures", offenders)


def check_ifc(path, config: Mapping[str, Any] | None = None, *, pavement_footprints=None, local: bool = False) -> list[dict[str, Any]]:
    """Check an IFC file against rules 7-13; ``pavement_footprints`` (shapely polygons) override the footprints derived from pavements."""
    import ifcopenshell
    cfg = _cfg(config)
    ifc = ifcopenshell.open(str(path))
    with shared_geometry():
        return [
            _rule_trees(ifc, cfg), _rule_curbs(ifc), _rule_pavement_thickness(ifc, cfg),
            _rule_terrain(ifc, pavement_footprints), _rule_georef(ifc, local), _rule_openings(ifc, cfg), _rule_ids(ifc),
            _rule_flush(ifc, cfg),
        ]


# ============================================================================== topology


def check_topology(polygons_by_kind: Mapping[str, Sequence[Polygon]], config: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Rule 14: all polygons valid; gap + overlap area of neighbouring pairs below ``pavement.max_gap_overlap_cm2``."""
    cfg = _cfg(config)
    limit = float(cfg.get("pavement", {}).get("max_gap_overlap_cm2", 1.0))
    reach = 0.05
    items = [(kind, i, p) for kind, polys in polygons_by_kind.items() for i, p in enumerate(polys)]
    invalid = [f"{k}[{i}] invalid" for k, i, p in items if not p.is_valid]
    worst = 0.0
    offenders: list[str] = []
    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            ka, ia, pa = items[a]
            kb, ib, pb = items[b]
            if not (pa.is_valid and pb.is_valid) or pa.distance(pb) > 2 * reach:
                continue
            overlap = pa.intersection(pb).area
            union = unary_union([pa, pb])
            closed = union.buffer(reach, join_style=2).buffer(-reach, join_style=2)
            gap = max(closed.area - union.area, 0.0)
            cm2 = (overlap + gap) * 1e4
            worst = max(worst, cm2)
            if cm2 >= limit:
                offenders.append(f"{ka}[{ia}] / {kb}[{ib}]: overlap {overlap * 1e4:.2f} cm2, gap {gap * 1e4:.2f} cm2")
    return [
        _result("14_topology_valid", not invalid, len(items), "all polygons valid", invalid),
        _result("14_topology_gap_overlap", not offenders, round(worst, 4), f"< {limit} cm2", offenders),
    ]


# ============================================================================== count consistency


def _count_dxf(msp, category: str) -> int | None:
    layer = DXF_CATEGORY_LAYERS.get(category)
    if layer is None:
        return None
    entities = msp.query(f'*[layer=="{layer}"]')
    if category == "curb":
        from samcloud.dxf.writer import ELEMENT_APP_ID

        # Partial matches and their fallback sections belong to one survey object.
        return len({e.get_xdata(ELEMENT_APP_ID)[0].value if e.has_xdata(ELEMENT_APP_ID) else e.dxf.handle
                    for e in [*entities, *msp.query('*[layer=="S-CURB-OK"]')]})
    if category == "shrub":
        return sum(1 for e in entities if e.dxftype() == "INSERT" and e.dxf.name == "SHRUB")
    if category == "stair":  # one stair = outline (closed polyline) + tread lines + walking line + arrow + label: count the outlines
        return sum(1 for e in entities if _is_closed(e))
    if category == "door":  # one door = leaf line + swing arc (outdoor_model.buildings.to_dxf_entities): count the leaves
        return sum(1 for e in entities if e.dxftype() != "ARC")
    if category == "tree":  # TREE_STEM / TREE_CROWN inserts (trunk and crown circle) are no trees
        return sum(1 for e in entities if not (e.dxftype() == "INSERT" and e.dxf.name in EXTRA_BLOCKS["S-TREE"]))
    if layer in AREA_LAYERS or category == "marking":
        rings = [e for e in entities if _is_closed(e)]
        others = 0 if category == "vegetation_area" else len(entities) - len(rings)
        return _count_exterior_rings(rings) + others
    return len(entities)


def _ring_polygon(entity) -> Polygon | None:
    """Closed polyline -> shapely polygon (None when degenerate)."""
    if entity.dxftype() == "LWPOLYLINE":
        pts = [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
    else:
        pts = [(float(v.dxf.location[0]), float(v.dxf.location[1])) for v in entity.vertices]
    if len(pts) < 3:
        return None
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly if isinstance(poly, Polygon) and not poly.is_empty else None


def _count_exterior_rings(rings: Sequence[Any]) -> int:
    """Count the exterior rings of the closed polylines of one layer (holes are not counted).

    The nesting depth decides: a ring inside an even number of other rings is an exterior (an
    island polygon inside another polygon's hole counts again), an odd depth is a hole.
    """
    polys = [_ring_polygon(e) for e in rings]
    count = 0
    for i, poly in enumerate(polys):
        if poly is None:
            count += 1
            continue
        depth = sum(
            1 for j, other in enumerate(polys)
            if j != i and other is not None and (other.area > poly.area or (other.area == poly.area and j < i)) and other.contains(poly)
        )
        count += 1 if depth % 2 == 0 else 0
    return count


def _count_ifc(ifc, category: str) -> int | None:
    if category not in IFC_CATEGORY_KEYWORDS and category not in IFC_CATEGORY_CLASSES:
        return None
    if category in ("building", "window", "door"):
        return len(_elements(ifc, IFC_CATEGORY_CLASSES[category][0]))
    terrain = {e.id() for e in _terrain_elements(ifc)}
    seen: dict[int, Any] = {}
    for cls in IFC_CATEGORY_CLASSES.get(category, IFC_DEFAULT_CLASSES):
        for e in _elements(ifc, cls, category):
            if e.id() not in terrain:
                seen[e.id()] = e
    if category == "manhole":
        for e in _elements(ifc, "IfcDistributionChamberElement"):
            if str(getattr(e, "PredefinedType", "") or "").upper() == "MANHOLE":
                seen[e.id()] = e
    return len(seen)


def count_consistency(scene_counts: Mapping[str, int], dxf_path, ifc_path) -> list[dict[str, Any]]:
    """Rule 15: per category the scene count must equal the DXF layer entity count and the IFC element count.

    ``gutter`` is its own category (``S-GUTR`` line and IFC "Wasserstein" per curb with a gutter stone). The
    geometry rules 16-17 (:func:`check_geometry_consistency`) are appended to the result list.
    """
    import ifcopenshell
    msp = ezdxf.readfile(str(dxf_path)).modelspace()
    ifc = ifcopenshell.open(str(ifc_path))
    results = []
    for category, expected in scene_counts.items():
        counts = {"scene": int(expected), "dxf": _count_dxf(msp, category), "ifc": _count_ifc(ifc, category)}
        wrong = [f"{src}={n} (scene={expected})" for src, n in counts.items() if src != "scene" and n is not None and n != expected]
        results.append(_result(f"15_count_{category}", not wrong, counts, "scene == dxf == ifc", wrong))
    return results + check_geometry_consistency(dxf_path, ifc_path)


# ============================================================================== geometry consistency (DXF vs IFC)

FENCE_LAYER = "S-FENC"
FENCE_Z_TOLERANCE_M = 0.03
FENCE_VERTEX_REACH_M = 0.08   # ribbon vertices lie within half the thickness (times the mitre factor) of the axis vertex
CURB_BODY_TOLERANCE_M = 0.005


def _dxf_points_xyz(msp, layer: str) -> np.ndarray:
    """All vertices (N,3) of the polylines on ``layer`` (LWPOLYLINE z = its elevation)."""
    rows: list[tuple[float, float, float]] = []
    for entity in msp.query(f'*[layer=="{layer}"]'):
        kind = entity.dxftype()
        if kind == "LWPOLYLINE":
            z = float(entity.dxf.elevation)
            rows += [(float(p[0]), float(p[1]), z) for p in entity.get_points("xy")]
        elif kind == "POLYLINE" and not _is_polyface(entity):
            rows += [(float(v.dxf.location.x), float(v.dxf.location.y), float(v.dxf.location.z)) for v in entity.vertices]
    return np.asarray(rows, dtype=float).reshape(-1, 3)


def _local_origin(ifc) -> np.ndarray:
    """``Origin`` of the ``SAMcloud_Frame`` property set: LOCAL IFC coordinates + origin = DXF coordinates."""
    import ifcopenshell.util.element as element_util
    frame = next((element_util.get_pset(p, "SAMcloud_Frame") for p in ifc.by_type("IfcProject")), None) or {}
    return np.asarray(json.loads(frame.get("Origin") or "[0, 0, 0]"), dtype=float)


def _ifc_to_lv95(ifc, verts: np.ndarray) -> np.ndarray:
    """Local IFC coordinates -> LV95/LN02 with the first IfcMapConversion; a LOCAL model only adds its frame origin."""
    conv = ifc.by_type("IfcMapConversion") if "IFC4" in ifc.schema else []
    if not conv:
        return verts + _local_origin(ifc)
    m = conv[0]
    a = float(m.XAxisAbscissa if m.XAxisAbscissa is not None else 1.0)
    b = float(m.XAxisOrdinate if m.XAxisOrdinate is not None else 0.0)
    scale = float(m.Scale if m.Scale is not None else 1.0)
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    return np.column_stack([m.Eastings + scale * (a * x - b * y), m.Northings + scale * (b * x + a * y), m.OrthogonalHeight + scale * z])


def _rule_fence_heights(msp, ifc) -> dict[str, Any] | None:
    """The top edge of every IFC fence body equals the DXF ``S-FENC`` line (z within 3 cm)."""
    from scipy.spatial import cKDTree
    dxf = _dxf_points_xyz(msp, FENCE_LAYER)
    fences = _elements(ifc, "IfcRailing", "fence")
    if len(dxf) == 0 or not fences:
        return None
    if len(msp.query(f'*[layer=="{FENCE_LAYER}"]')) != len(fences):
        return _result("16_fence_top_ifc_vs_dxf", True, {"skipped": "S-FENC carries more lines than fences (bottom edges)"}, f"<= {FENCE_Z_TOLERANCE_M} m")
    meshes = [m for m in (_world_mesh(f) for f in fences) if m is not None]
    if not meshes:
        return None
    verts = _ifc_to_lv95(ifc, np.vstack([m[0] for m in meshes]))
    tree = cKDTree(verts[:, :2])
    offenders, worst = [], 0.0
    for p in dxf:
        near = tree.query_ball_point(p[:2], FENCE_VERTEX_REACH_M)
        if not near:
            offenders.append(f"({p[0]:.2f}, {p[1]:.2f}): no IFC fence vertex")
            continue
        # the ribbon repeats the DXF vertex as its top vertices (beside the axis by half the thickness): the best match counts
        dev = float(np.min(np.abs(verts[near, 2] - float(p[2]))))
        worst = max(worst, dev)
        if dev > FENCE_Z_TOLERANCE_M:
            offenders.append(f"({p[0]:.2f}, {p[1]:.2f}): IFC top differs by {dev:.3f} m")
    return _result("16_fence_top_ifc_vs_dxf", not offenders, {"vertices": int(len(dxf)), "max_dev_m": round(worst, 4)}, f"<= {FENCE_Z_TOLERANCE_M} m", offenders[:MAX_OFFENDERS])


def _rule_curb_body_height(msp, ifc) -> dict[str, Any] | None:
    """No IFC curb body rises above its DXF axis (``S-CURB``) by more than 5 mm."""
    from scipy.spatial import cKDTree
    dxf = _dxf_points_xyz(msp, CURB_LAYER)
    curbs = _elements(ifc, "IfcCivilElement", "curb")
    if len(dxf) == 0 or not curbs:
        return None
    tree = cKDTree(dxf[:, :2])
    offenders, checked = [], 0
    for curb in curbs:
        mesh = _world_mesh(curb)
        if mesh is None:
            continue
        verts = _ifc_to_lv95(ifc, mesh[0])
        near = {i for hits in tree.query_ball_point(verts[:, :2], 0.5) for i in hits}
        if not near:
            continue
        checked += 1
        excess = float(verts[:, 2].max()) - float(dxf[sorted(near), 2].max())
        if excess > CURB_BODY_TOLERANCE_M:
            offenders.append(f"{_label_ifc(curb)}: body {excess:.3f} m above the S-CURB axis")
    return _result("17_curb_body_below_axis", not offenders, {"curbs": checked}, f"body max z <= axis z + {CURB_BODY_TOLERANCE_M} m", offenders[:MAX_OFFENDERS])


SURFACE_FLUSH_TOLERANCE_M = 0.01
CURB_FLUSH_MAX_SLOPE = 0.3   # lateral surface gradient beyond which a curb is not judged against an upper surface


def _surface_function(ifc):
    """Height of the IFC ground surface (terrain + pavement top faces) at plan positions: ``f(xy (N,2)) -> z (N,)`` (NaN outside)."""
    import shapely
    tris = []
    for element in [*_terrain_elements(ifc), *_pavements(ifc)]:
        mesh = _world_mesh(element)
        if mesh is None:
            continue
        verts, faces = mesh
        t = verts[faces]
        normal_z = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2]
        up = normal_z > 1e-9
        tris.append(t[up])
    if not tris:
        return None
    tri = np.concatenate(tris)
    tree = shapely.STRtree(shapely.polygons(np.concatenate([tri[:, :, :2], tri[:, :1, :2]], axis=1)))

    def height(xy) -> np.ndarray:
        q = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = np.full(len(q), np.nan)
        qi, ti = tree.query(shapely.points(q), predicate="intersects")
        if len(qi) == 0:
            return out
        a, b, c = tri[ti, 0], tri[ti, 1], tri[ti, 2]
        d1, d2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
        den = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        rel = q[qi] - a[:, :2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (rel[:, 0] * d2[:, 1] - d2[:, 0] * rel[:, 1]) / den
            w = (d1[:, 0] * rel[:, 1] - rel[:, 0] * d1[:, 1]) / den
        z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + w * (c[:, 2] - a[:, 2])
        ok = np.isfinite(z)
        for k in np.flatnonzero(ok):
            out[qi[k]] = z[k] if np.isnan(out[qi[k]]) else max(out[qi[k]], z[k])
        return out

    return height


def _top_vertices(verts: np.ndarray) -> np.ndarray:
    """Highest vertex per plan position (1 mm grid): the top face of a body."""
    keys = np.round(verts[:, :2], 3)
    order = np.lexsort((-verts[:, 2], keys[:, 1], keys[:, 0]))
    first = np.r_[True, np.any(np.diff(keys[order], axis=0) != 0, axis=1)]
    return verts[order][first]


def _dxf_curb_polylines(msp) -> list[np.ndarray]:
    out = []
    for entity in msp.query(f'*[layer=="{CURB_LAYER}"]'):
        kind = entity.dxftype()
        if kind == "LWPOLYLINE":
            z = float(entity.dxf.elevation)
            pts = [(float(p[0]), float(p[1]), z) for p in entity.get_points("xy")]
        elif kind == "POLYLINE" and not _is_polyface(entity):
            pts = [(float(v.dxf.location.x), float(v.dxf.location.y), float(v.dxf.location.z)) for v in entity.vertices]
        else:
            continue
        if len(pts) >= 2:
            out.append(np.asarray(pts, dtype=float))
    return out


def _rule_gutter_curb_flush(msp, ifc) -> dict[str, Any] | None:
    """Gutter top = road surface (1 cm) and curb top = upper surface beside the curb (1 cm), against the IFC terrain/pavement surface.

    Gutter: centres of the upward faces of every gutter body against the surface at the same position. Curb: every vertex
    of the DXF ``S-CURB`` axis against the highest surface on the curb line and 1 cm to either side (the TIN step top edge lies on the line).
    """
    gutters = _elements(ifc, "IfcCivilElement", "gutter")
    curbs = _dxf_curb_polylines(msp)
    if not gutters and not curbs:
        return None
    surface = _surface_function(ifc)
    if surface is None:
        return None
    offenders: list[str] = []
    gutter_dev: list[float] = []
    p90_gutter: list[float] = []
    p90_curb: list[float] = []
    for element in gutters:
        mesh = _world_mesh(element)
        if mesh is None:
            continue
        tri = mesh[0][mesh[1]]
        up = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2] > 1e-9
        centres = tri[up].mean(axis=1)
        dev = centres[:, 2] - surface(centres[:, :2])
        dev = np.abs(dev[np.isfinite(dev)])
        if len(dev) == 0:
            continue
        gutter_dev.append(float(np.median(dev)))
        p90_gutter.append(float(np.percentile(dev, 90)))
        if gutter_dev[-1] > SURFACE_FLUSH_TOLERANCE_M:
            offenders.append(f"{_label_ifc(element)}: gutter top differs from the surface by {gutter_dev[-1]:.3f} m (median; p90 {p90_gutter[-1]:.3f})")
    conv = ifc.by_type("IfcMapConversion") if "IFC4" in ifc.schema else []
    shift = np.array([float(conv[0].Eastings), float(conv[0].Northings), float(conv[0].OrthogonalHeight)]) if conv else _local_origin(ifc)
    curb_dev: list[float] = []
    wall_geom = _site_wall_geometry(ifc)
    for number, poly in enumerate(curbs):
        local = poly - shift
        seg = np.diff(local[:, :2], axis=0)
        seg = seg / np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-12)[:, None]
        tang = np.vstack([seg[:1], seg[:-1] + seg[1:], seg[-1:]])
        tang = tang / np.maximum(np.hypot(tang[:, 0], tang[:, 1]), 1e-12)[:, None]
        nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
        zl, zr = surface(local[:, :2] + nrm * 0.01), surface(local[:, :2] - nrm * 0.01)
        z0 = surface(local[:, :2])
        zl_far, zr_far = surface(local[:, :2] + nrm * 0.3), surface(local[:, :2] - nrm * 0.3)
        with np.errstate(all="ignore"):
            upper = np.where(np.isfinite(z0), np.fmax(np.fmax(zl, zr), z0), np.nan)  # the curb line lies on the step top edge: the upper side wins within 1 cm; no surface under the line, no verdict
            steep = np.abs(zl_far - zr_far) / 0.6 > CURB_FLUSH_MAX_SLOPE  # on a steep slope "upper side" has no meaning
            upper = np.where(steep, np.nan, upper)
        dev = np.abs(local[:, 2] - upper)
        if wall_geom is not None:  # vertices under a site-wall body are hidden joints
            import shapely

            under_wall = np.asarray(shapely.dwithin(shapely.points(local[:, 0], local[:, 1]), wall_geom, SITE_WALL_SKIP_M), dtype=bool)
            dev = np.where(under_wall, np.nan, dev)
        dev = dev[np.isfinite(dev)]
        if len(dev) == 0:
            continue
        curb_dev.append(float(np.median(dev)))
        p90_curb.append(float(np.percentile(dev, 90)))
        if curb_dev[-1] > SURFACE_FLUSH_TOLERANCE_M:
            offenders.append(f"S-CURB line {number} (LV95 {poly[0, 0]:.1f}, {poly[0, 1]:.1f}): curb top differs from the upper surface by {curb_dev[-1]:.3f} m (median; p90 {p90_curb[-1]:.3f})")
    return _result("19_gutter_curb_flush_with_surface", not offenders,
                   {"gutters": len(gutter_dev), "curbs": len(curb_dev), "max_median_gutter_m": round(max(gutter_dev, default=0.0), 4),
                    "max_median_curb_m": round(max(curb_dev, default=0.0), 4), "max_p90_gutter_m": round(max(p90_gutter, default=0.0), 4),
                    "max_p90_curb_m": round(max(p90_curb, default=0.0), 4)},
                   f"median |top - surface| <= {SURFACE_FLUSH_TOLERANCE_M} m; joints under site-wall bodies are not evaluated",
                   offenders[:MAX_OFFENDERS])


# Pset / quantity set suffix per outdoor category (``SAMcloud_<suffix>`` and ``Qto_SAMcloud_<suffix>``).
ATTRIBUTE_SET_SUFFIX: dict[str, str] = {
    "terrain": "Terrain", "tree": "Tree", "shrub": "Shrub", "lawn": "VegetationArea", "site_wall": "SiteWall", "fence": "Fence",
    "road": "Pavement", "sidewalk": "Pavement", "path": "Pavement", "curb": "Curb", "gutter": "Gutter", "marking": "Marking",
    "manhole": "Manhole", "roof": "Roof",
}
ATTRIBUTE_TOLERANCE_M = 0.01
ATTRIBUTE_MATCH_REACH_M = 1.0


def _rule_ifc_attribute_sets(ifc) -> dict[str, Any] | None:
    """Rule 20: every outdoor product (and building) carries its ``SAMcloud_<Category>`` Pset, ``Qto_SAMcloud_<Category>`` quantity set and ``SAMcloud_Herkunft``."""
    import ifcopenshell.util.element as element_util
    from samcloud.bim.core.ifc.outdoor import outdoor_category_of_product
    checked, offenders = 0, []
    for product in ifc.by_type("IfcProduct"):
        category = "building" if product.is_a("IfcBuilding") else outdoor_category_of_product(product)
        suffix = "Building" if category == "building" else ATTRIBUTE_SET_SUFFIX.get(category or "")
        if suffix is None:
            continue
        checked += 1
        sets = element_util.get_psets(product)
        missing = [name for name in (f"SAMcloud_{suffix}", f"Qto_SAMcloud_{suffix}", "SAMcloud_Herkunft") if name not in sets]
        if missing:
            offenders.append(f"{_label_ifc(product)}: missing {', '.join(missing)}")
    if checked == 0:
        return None
    return _result("20_ifc_attribute_sets", not offenders, {"products": checked, "missing": len(offenders)},
                   "every outdoor product has SAMcloud_<Category>, Qto_SAMcloud_<Category> and SAMcloud_Herkunft", offenders[:MAX_OFFENDERS])


def _dxf_attribute_number(insert, *tags: str) -> float | None:
    """First number found in the attributes ``tags`` of an INSERT (``"903.39"`` or ``"KRONE=1.99 m"``)."""
    import re
    values = {a.dxf.tag.upper(): a.dxf.text for a in insert.attribs}
    for tag in tags:
        match = re.search(r"-?\d+(?:\.\d+)?", values.get(tag, ""))
        if match:
            return float(match.group(0))
    return None


def _rule_ifc_attributes_vs_dxf(msp, ifc) -> dict[str, Any] | None:
    """Rule 21: IFC manhole ``Deckelhoehe_LN02`` == DXF ``Z_DECKEL`` and tree ``Kronendurchmesser_m`` == DXF ``KRONE`` (within 1 cm)."""
    import ifcopenshell.util.element as element_util
    from scipy.spatial import cKDTree
    from samcloud.bim.core.ifc.outdoor import outdoor_category_of_product

    def dxf_values(layer: str, block: str, *tags: str) -> tuple[np.ndarray, list[float | None]]:
        inserts = [e for e in msp.query(f'INSERT[layer=="{layer}"]') if e.dxf.name == block]
        xy = np.asarray([(e.dxf.insert.x, e.dxf.insert.y) for e in inserts], dtype=float).reshape(-1, 2)
        return xy, [_dxf_attribute_number(e, *tags) for e in inserts]

    compared = {"manhole": 0, "tree": 0}
    offenders: list[str] = []
    worst = 0.0
    from samcloud.bim.core.ifc.outdoor_props import local_property_name

    local = "IFC4" in ifc.schema and not ifc.by_type("IfcMapConversion")
    tree_keys = (("Kronenmitte_LV95_E", "Kronenmitte_LV95_N"), ("Stamm_LV95_E", "Stamm_LV95_N"))
    for category, layer, block, tags, keys, prop in (
        ("manhole", "S-MANH", "MANHOLE", ("Z_DECKEL",), (("LV95_E", "LV95_N"),), "Deckelhoehe_LN02"),
        ("tree", "S-TREE", "TREE", ("CROWN_DIA", "KRONE"), tree_keys, "Kronendurchmesser_m"),
        # Every tree dimension of the IFC equals the DXF attribute (total / trunk / crown height, trunk diameter)
        ("tree", "S-TREE", "TREE", ("HEIGHT",), tree_keys, "Hoehe_m"),
        ("tree", "S-TREE", "TREE", ("TRUNK_DIA",), tree_keys, "Stammdurchmesser_m"),
        ("tree", "S-TREE", "TREE", ("TRUNK_H",), tree_keys, "Stammhoehe_m"),
        ("tree", "S-TREE", "TREE", ("CROWN_H",), tree_keys, "Kronenhoehe_m"),
    ):
        if local:
            prop = local_property_name(prop)
            keys = [(local_property_name(east), local_property_name(north)) for east, north in keys]
        xy, values = dxf_values(layer, block, *tags)
        tree = cKDTree(xy) if len(xy) else None
        pset_name = f"SAMcloud_{ATTRIBUTE_SET_SUFFIX[category]}"
        for product in ifc.by_type("IfcProduct"):
            if outdoor_category_of_product(product) != category:
                continue
            props = element_util.get_psets(product).get(pset_name, {})
            if prop not in props:
                continue  # missing attribute sets are reported by rule 20
            if isinstance(props[prop], str):
                continue  # legacy text value ("nicht gemessen"): nothing to compare
            if tree is None:
                continue  # the DXF has no such block at all: the counts (rule 15) and block rule 1 report that
            best = None
            for east, north in keys:
                if east in props and north in props:
                    distance, index = tree.query([props[east], props[north]])
                    if best is None or distance < best[0]:
                        best = (float(distance), int(index))
            extra = category == "tree" and prop != "Kronendurchmesser_m"
            if extra and best is not None and best[0] <= ATTRIBUTE_MATCH_REACH_M and values[best[1]] is None:
                continue  # an older DXF without this attribute: the block rule (1) reports missing attributes
            if best is None or best[0] > ATTRIBUTE_MATCH_REACH_M or values[best[1]] is None:
                offenders.append(f"{_label_ifc(product)}: no matching DXF {block} insert within {ATTRIBUTE_MATCH_REACH_M} m")
                continue
            if category != "tree" or prop == "Kronendurchmesser_m":
                compared[category] += 1
            else:
                compared[f"tree_{prop}"] = compared.get(f"tree_{prop}", 0) + 1
            deviation = abs(float(props[prop]) - float(values[best[1]]))
            worst = max(worst, deviation)
            if deviation > ATTRIBUTE_TOLERANCE_M:
                offenders.append(f"{_label_ifc(product)}: {prop} {props[prop]} vs DXF {values[best[1]]} (deviation {deviation:.3f} m)")
    if not any(compared.values()) and not offenders:
        return None
    return _result("21_ifc_attributes_vs_dxf", not offenders, {**compared, "max_deviation_m": round(worst, 4)},
                   f"manhole Deckelhoehe_LN02 == DXF Z_DECKEL, tree Kronendurchmesser_m / Hoehe_m / Stammdurchmesser_m / Stammhoehe_m / Kronenhoehe_m == DXF within {ATTRIBUTE_TOLERANCE_M} m", offenders[:MAX_OFFENDERS])


def check_geometry_consistency(dxf_path, ifc_path) -> list[dict[str, Any]]:
    """Rules 16-17 and 19-21: fence top edge IFC == DXF (3 cm), curb bodies never above their DXF axis (5 mm), gutter / curb tops flush with the surface (1 cm), attribute sets present, IFC manhole cover height / tree crown == DXF (1 cm)."""
    import ifcopenshell
    msp = ezdxf.readfile(str(dxf_path)).modelspace()
    ifc = ifcopenshell.open(str(ifc_path))
    with shared_geometry():
        rules = (_rule_fence_heights(msp, ifc), _rule_curb_body_height(msp, ifc), _rule_gutter_curb_flush(msp, ifc),
                 _rule_ifc_attribute_sets(ifc), _rule_ifc_attributes_vs_dxf(msp, ifc))
    return [r for r in rules if r is not None]


# ============================================================================== report


def write_qa_report(results: Sequence[Mapping[str, Any]], out_dir) -> tuple[Path, Path]:
    """Write ``qa_cad_report.json`` and a German markdown table ``qa_cad_report.md``; return both paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "qa_cad_report.json"
    md_path = out / "qa_cad_report.md"
    json_path.write_text(json.dumps(list(results), indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    def cell(value: Any) -> str:
        text = json.dumps(value, ensure_ascii=False, default=str) if not isinstance(value, str) else value
        return text.replace("|", "/").replace("\n", " ")

    passed = sum(1 for r in results if r["ok"])
    lines = [
        "# CAD/BIM-Qualitaetspruefung", "",
        f"Ergebnis: {passed} von {len(results)} Regeln erfuellt.", "",
        "| Regel | OK | Wert | Grenze | Beispiele |", "|---|---|---|---|---|",
    ]
    for r in results:
        examples = "; ".join(r.get("offenders", [])[:3])
        lines.append(f"| {cell(r['rule'])} | {'ja' if r['ok'] else 'NEIN'} | {cell(r['value'])} | {cell(r['threshold'])} | {cell(examples)} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
