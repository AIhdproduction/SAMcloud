# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor quality checks of the furniture layout and of the exports (Pruefsumme v2).

* ``indoor.furniture_overlap``  objects do not overlap (plan footprint and height band); duplicates are named
* ``indoor.kitchen_plausible``  kitchen runs, worktops and bar tops: height, depth, no doubled tops, not in a wall
* ``indoor.dxf_ifc_match``      the exported 2D DXF and the IFC of the same plan agree element by element

All read-only.  The IFC side of dxf_ifc_match is the IFC scene of the plan the IFC export was made from
(``export.json`` "plan_model_sha256" equals the current plan_model.json; else the check is skipped until the next export);
the DXF side is the last DXF export.  DXF entities are matched by an element id in their XDATA when the writer stores
one, otherwise by geometry.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.assistant.quality.common import Skip, mtime, polygon_of, ratio_score, result
from samcloud.assistant.quality.model import Check

# ----------------------------------------------------------------------------------------------- object roles
_ROLE_WORDS: dict[str, tuple[str, ...]] = {
    "top": ("worktop", "arbeitsplatte", "bar top", "bar_top", "theke", "counter top", "countertop", "tresen"),
    "base": ("kitchen_base", "kitchen base", "kitchen cabinet", "unterschrank", "dishwasher", "geschirrspüler", "oven", "backofen"),
    "insert": ("kitchen_sink", "kitchen sink", "spüle", "sink", "cooktop", "hob", "kochfeld", "stove", "herd", "washbasin", "lavabo",
               "waschbecken"),
    "upper": ("upper_cabinet", "upper cabinet", "oberschrank", "wall cabinet", "hängeschrank", "range hood", "dunstabzug"),
    "tall": ("tall_unit", "tall unit", "hochschrank", "refrigerator", "fridge", "kühlschrank", "oven tower"),
    "seat": ("chair", "stuhl", "stool", "hocker", "bar stool", "barhocker", "office chair", "bürostuhl", "bench", "bank"),
    "table": ("table", "tisch", "desk", "schreibtisch", "dining table", "esstisch", "coffee table", "couchtisch"),
    "bed": ("bed", "bett"),
    "soft": ("pillow", "kissen", "blanket", "decke", "mattress", "matratze", "rug", "teppich"),
    "device": ("monitor", "television", "tv", "fernseher", "screen", "computer", "lamp", "lampe", "microwave", "mikrowelle"),
}
_KITCHEN_ROLES = ("top", "base", "upper", "tall")


def roles(item: Any) -> set[str]:
    text = " ".join(str(getattr(item, name, "") or "") for name in ("catalogue_kind", "semantic_label", "label"))
    lowered = f" {text.casefold().replace('_', ' ')} "
    found = set()
    for role, words in _ROLE_WORDS.items():
        for word in words:
            if re.search(r"(?<![a-zäöüß])" + re.escape(word.casefold().replace("_", " ")) + r"(?![a-zäöüß])", lowered):
                found.add(role)
                break
    if "top" in found:
        found.discard("table")  # "bar top", "counter top" are no tables
    if "tall" in found or "upper" in found:
        found.discard("base")
    return found


def _label(item: Any) -> str:
    return str(item.semantic_label or item.label or item.catalogue_kind or "object")


def _z_band(ctx: Any, item: Any) -> tuple[float, float] | None:
    if item.z_min is None or item.z_max is None:
        return None
    floor = float(ctx.plan.floor_z) / ctx.upm
    return float(item.z_min) / ctx.upm - floor, float(item.z_max) / ctx.upm - floor


def _shapes(ctx: Any) -> list[tuple[Any, Any, set[str], tuple[float, float] | None]]:
    from shapely import affinity

    rows = []
    for item in ctx.plan.furniture:
        polygon = polygon_of(item.footprint)
        if polygon is None:
            continue
        if ctx.upm != 1.0:
            polygon = affinity.scale(polygon, xfact=1.0 / ctx.upm, yfact=1.0 / ctx.upm, origin=(0.0, 0.0))
        if polygon.area < 0.01:
            continue
        rows.append((item, polygon, roles(item), _z_band(ctx, item)))
    return rows


def _allowed(first: set[str], second: set[str]) -> bool:
    """Overlaps that are built that way: an insert in a top / base, a seat under a table or top, soft items on a bed,
    devices on tables / tops."""
    pairs = (("insert", "top"), ("insert", "base"), ("seat", "table"), ("seat", "top"), ("soft", "bed"), ("device", "table"),
             ("device", "top"), ("device", "base"), ("soft", "seat"))
    return any((a in first and b in second) or (a in second and b in first) for a, b in pairs)


def check_furniture_overlap(ctx: Any) -> Check:
    rows = _shapes(ctx)
    if len(rows) < 2:
        raise Skip("fewer than two furniture objects")
    from shapely.strtree import STRtree

    tree = STRtree([row[1] for row in rows])
    findings: list[dict[str, Any]] = []
    for i, (item, polygon, role, band) in enumerate(rows):
        for j in tree.query(polygon):
            j = int(j)
            if j <= i:
                continue
            other, other_polygon, other_role, other_band = rows[j]
            common = float(polygon.intersection(other_polygon).area)
            smaller = min(polygon.area, other_polygon.area)
            if common < 0.02 or common < 0.10 * smaller:
                continue
            union = float(polygon.union(other_polygon).area)
            iou = common / union if union > 0 else 0.0
            z_overlap = None
            if band is not None and other_band is not None:
                z_overlap = min(band[1], other_band[1]) - max(band[0], other_band[0])
                thinner = min(band[1] - band[0], other_band[1] - other_band[0])
                if z_overlap <= min(0.05, 0.5 * max(thinner, 0.0)):
                    continue  # stacked (top on base, upper cabinet above, monitor on desk); thin tops compare by half their thickness
            same_kind = bool(role & other_role) or _label(item).casefold() == _label(other).casefold()
            duplicate = iou >= 0.5 and same_kind
            if not duplicate and _allowed(role, other_role):
                continue
            kind = "duplicate" if duplicate else "overlap"
            findings.append({"ids": [str(item.id), str(other.id)], "kind": kind, "overlap_m2": round(common, 2),
                             "share": round(common / smaller, 2), "iou": round(iou, 2),
                             "z_overlap_m": None if z_overlap is None else round(z_overlap, 2),
                             "text": f"{item.id} ({_label(item)}) and {other.id} ({_label(other)}) "
                                     + (f"are the same object twice (IoU {iou:.2f})" if duplicate else
                                        f"overlap by {common:.2f} m2 ({common / smaller * 100:.0f} % of the smaller)")})
    ids = sorted({element for finding in findings for element in finding["ids"]})
    score = ratio_score(2 * len(ids), len(rows))
    details = ("no furniture objects overlap" if not findings else
               "; ".join(f["text"] for f in findings[:6]) + " -- delete the duplicate or fit both to their points")
    return result("indoor.furniture_overlap", score, not findings, details, ids,
                  metrics={"furniture": len(rows), "pairs": len(findings), "findings": findings[:20]})


# ------------------------------------------------------------------------------------------------------- kitchen

# role -> (top height above floor min, max), (depth min, max)
KITCHEN_RULES: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "base": ((0.75, 0.97), (0.40, 0.72)),
    "worktop": ((0.80, 1.00), (0.40, 0.80)),
    "bar": ((0.95, 1.20), (0.20, 0.80)),
    "upper": ((1.70, 2.60), (0.15, 0.45)),
}
WALL_PENETRATION_M = 0.03
# P1c: with enough own points the measured top / depth replace the type ranges above (those stay the fallback)
KITCHEN_MIN_POINTS = 150
KITCHEN_TOP_TOL_M = 0.06
KITCHEN_DEPTH_TOL_M = 0.08


def _kitchen_role(item: Any, role: set[str]) -> str | None:
    text = " ".join(str(getattr(item, name, "") or "") for name in ("catalogue_kind", "semantic_label", "label")).casefold()
    if "top" in role:
        return "bar" if any(word in text for word in ("bar", "theke", "tresen", "counter")) and "worktop" not in text else "worktop"
    if "upper" in role:
        return "upper"
    if "base" in role:
        return "base"
    return None


def check_kitchen_plausible(ctx: Any) -> Check:
    from samcloud.assistant.quality.indoor_fit import rectangle_of

    rows = [row for row in _shapes(ctx) if _kitchen_role(row[0], row[2]) is not None]
    if not rows:
        raise Skip("no kitchen units, worktops or bar tops")
    walls = ctx.wall_union
    if walls is not None and ctx.upm != 1.0:
        from shapely import affinity

        walls = affinity.scale(walls, xfact=1.0 / ctx.upm, yfact=1.0 / ctx.upm, origin=(0.0, 0.0))
    problems: dict[str, list[str]] = {}
    findings: list[dict[str, Any]] = []
    tops = [row for row in rows if _kitchen_role(row[0], row[2]) in ("worktop", "bar")]
    measured = _kitchen_measures(ctx)
    checked_by_points = 0
    for item, polygon, role, band in rows:
        kind = _kitchen_role(item, role)
        texts = problems.setdefault(str(item.id), [])
        (h_low, h_high), (d_low, d_high) = KITCHEN_RULES[kind]  # type: ignore[index]
        points = measured.get(str(item.id)) or {}
        by_points = int(points.get("points") or 0) >= KITCHEN_MIN_POINTS
        checked_by_points += int(by_points)
        if band is not None:
            top = band[1]
            if by_points and points.get("top_m") is not None:
                # P1c: the measured top of the unit's own points replaces the type range
                if abs(top - float(points["top_m"])) > KITCHEN_TOP_TOL_M:
                    texts.append(f"top at {top:.2f} m, its points end at {float(points['top_m']):.2f} m")
            elif not h_low <= top <= h_high:
                texts.append(f"top at {top:.2f} m (a {kind} {h_low:.2f}-{h_high:.2f} m)")
        rectangle = rectangle_of(polygon)
        if rectangle is not None and rectangle[0] >= 0.3:
            depth = rectangle[1]
            if by_points and points.get("depth_m") is not None and kind != "bar":
                if abs(depth - float(points["depth_m"])) > KITCHEN_DEPTH_TOL_M:
                    texts.append(f"{depth:.2f} m deep, its points {float(points['depth_m']):.2f} m")
            elif not d_low <= depth <= d_high:
                texts.append(f"{depth:.2f} m deep (a {kind} {d_low:.2f}-{d_high:.2f} m)")
        if walls is not None and rectangle is not None and kind != "upper":
            inside = float(polygon.intersection(walls).area)
            depth_in = inside / max(rectangle[0], 1e-9)
            if depth_in > WALL_PENETRATION_M and inside > 0.01:
                texts.append(f"reaches {depth_in * 100:.0f} cm into a wall")
    for i, (item, polygon, _role, _band) in enumerate(tops):
        for other, other_polygon, _r, _b in tops[i + 1:]:
            common = float(polygon.intersection(other_polygon).area)
            smaller = min(polygon.area, other_polygon.area)
            if common >= 0.05 and common >= 0.15 * smaller:
                text = f"overlaps the top {{}} by {common:.2f} m2 (one top per surface)"
                problems[str(item.id)].append(text.format(other.id))
                problems[str(other.id)].append(text.format(item.id))
    for item, _polygon, role, _band in rows:
        texts = problems.get(str(item.id)) or []
        if texts:
            findings.append({"ids": [str(item.id)], "kind": _kitchen_role(item, role), "problems": texts[:4],
                             "text": f"{item.id} ({_label(item)}): " + "; ".join(texts[:3])})
    bad = [f["ids"][0] for f in findings]
    score = max(0.0, 1.0 - 1.5 * len(bad) / len(rows))
    details = ("kitchen units, worktops and bar tops are plausible" if not findings else
               "; ".join(f["text"] for f in findings[:6]) + " -- fit each unit to its points: base 0.6 m deep / 0.9 m high, one top per surface, "
               "front against the wall face, a bar is one raised top")
    return result("indoor.kitchen_plausible", score, not findings, details, bad,
                  metrics={"units": len(rows), "bad": len(bad), "by_points": checked_by_points, "findings": findings[:20]})


def _kitchen_measures(ctx: Any) -> dict[str, dict[str, Any]]:
    """Measured top / depth of the kitchen units against their points (empty without a cloud)."""
    if getattr(ctx, "cloud", None) is None:
        return {}
    try:
        from samcloud.assistant.quality.realism_checks import furniture_measures

        return furniture_measures(ctx)
    except Exception:  # noqa: BLE001 - no measurement: the type ranges stay the rule
        return {}


# ------------------------------------------------------------------------------------------------- DXF <-> IFC

FURNITURE_LAYER_WORDS = ("FURN", "EINB", "OBEN", "SANI", "MOEB", "MÖB", "KUECH", "KITCH", "CLNG")
_ID_PATTERN = re.compile(r"^[A-Z]{1,3}\d{2,4}[a-z]?$")
_HEIGHT_PATTERN = re.compile(r"\bh\s*=\s*(\d+(?:[.,]\d+)?)")


def _dxf_path(ctx: Any) -> tuple[Path, dict[str, Any]]:
    export_dir = ctx.project / "products" / "dxf" / "export"
    try:
        info = json.loads((export_dir / "last_export.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Skip("no DXF export yet") from None
    if str(info.get("level") or ctx.scope) != str(ctx.scope):
        raise Skip(f"the last DXF export is of level {info.get('level')}")
    if str(info.get("coordinates") or "local") != "local":
        raise Skip("the DXF export is not in local plan coordinates")
    files = [Path(item) for item in info.get("files") or []]
    files = [item if item.is_absolute() else export_dir / item for item in files]
    files = [item for item in files if item.is_file()]
    if not files:
        raise Skip("the exported DXF file is missing")
    return next((item for item in files if item.name.endswith("_clean.dxf")), files[0]), info


def _xdata_id(entity: Any) -> str | None:
    try:
        for appid in list(getattr(entity, "xdata", None).data.keys()) if getattr(entity, "xdata", None) is not None else []:
            for code, value in entity.get_xdata(appid):
                if code == 1000 and _ID_PATTERN.match(str(value).strip()):
                    return str(value).strip()
    except Exception:  # noqa: BLE001 - odd XDATA: geometry matching
        return None
    return None


def read_dxf_objects(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Furniture outlines (closed / open polylines, block extents), furniture texts and opening blocks of a 2D DXF."""
    import ezdxf
    from ezdxf import bbox as ezbbox
    from shapely.geometry import LineString, Polygon, box

    document = ezdxf.readfile(str(path))
    shapes: list[dict[str, Any]] = []
    texts: list[dict[str, Any]] = []
    openings: list[dict[str, Any]] = []
    for entity in document.modelspace():
        kind = entity.dxftype()
        layer = str(entity.dxf.get("layer", "0")).upper()
        try:
            if kind in ("TEXT", "MTEXT"):
                value = str(entity.dxf.text) if kind == "TEXT" else str(entity.plain_text())
                texts.append({"layer": layer, "text": value, "xy": np.asarray(entity.dxf.insert, float)[:2],
                              "id": _xdata_id(entity)})
                continue
            if "DOOR" in layer or "WIND" in layer:  # a door / window symbol: block, leaf lines, swing arc, label
                if kind == "LINE":
                    point = (np.asarray(entity.dxf.start, float)[:2] + np.asarray(entity.dxf.end, float)[:2]) / 2.0
                elif kind in ("ARC", "CIRCLE"):
                    point = np.asarray(entity.dxf.center, float)[:2]
                elif kind == "LWPOLYLINE":
                    point = np.asarray([p[:2] for p in entity.get_points("xy")], float).mean(axis=0)
                elif kind == "INSERT":
                    point = np.asarray(entity.dxf.insert, float)[:2]
                else:
                    point = None
                if point is not None:
                    openings.append({"layer": layer, "xy": point, "id": _xdata_id(entity)})
                continue
            if not any(word in layer for word in FURNITURE_LAYER_WORDS):
                continue
            geometry = None
            if kind == "LWPOLYLINE":
                points = [tuple(p[:2]) for p in entity.get_points("xy")]
                if len(points) >= 3 and (entity.closed or np.allclose(points[0], points[-1])):
                    geometry = Polygon(points).buffer(0)
                elif len(points) >= 2:  # open: a drawn edge (front line of a kitchen run, a symbol stroke)
                    geometry = LineString(points)
            elif kind == "LINE":
                geometry = LineString([tuple(entity.dxf.start)[:2], tuple(entity.dxf.end)[:2]])
            elif kind == "INSERT":
                extent = ezbbox.extents([entity])
                if extent.has_data:
                    geometry = box(extent.extmin[0], extent.extmin[1], extent.extmax[0], extent.extmax[1])
            elif kind in ("CIRCLE", "ARC"):
                geometry = LineString([tuple(entity.dxf.center)[:2], tuple(entity.dxf.center)[:2]]).buffer(float(entity.dxf.radius))
            if geometry is None or geometry.is_empty:
                continue
            coords = np.round(np.asarray(geometry.exterior.coords if geometry.geom_type == "Polygon" else geometry.coords)[:, :2], 2)
            key = (layer, kind, min(coords.tobytes(), coords[::-1].tobytes()))
            shapes.append({"layer": layer, "geometry": geometry, "id": _xdata_id(entity), "type": kind, "key": key})
        except Exception:  # noqa: BLE001 - one odd entity does not stop the check
            continue
    return {"shapes": shapes, "texts": texts, "openings": openings}


def _ifc_furniture(ctx: Any) -> list[dict[str, Any]]:
    from shapely.geometry import Polygon

    rows = []
    elevation = float(ctx.plan.floor_z) / ctx.upm
    for element in ctx.scene.elements.values():
        if element.kind.value != "furniture":
            continue
        params = element.params
        footprint = getattr(params, "footprint", None)
        if not footprint or len(footprint) < 3:
            continue
        polygon = Polygon(footprint).buffer(0)
        if polygon.is_empty:
            continue
        top, bottom = getattr(params, "z_top", None), getattr(params, "z_bottom", None)
        rows.append({"id": str(element.tag or element.id), "polygon": polygon, "ifc_class": str(element.ifc_class or ""),
                     "label": str(getattr(params, "label", "") or element.name or ""),
                     "semantic": str(getattr(params, "semantic_label", "") or ""),
                     "top_m": None if top is None else float(top) - elevation,
                     "bottom_m": None if bottom is None else float(bottom) - elevation})
    return rows


def _sha256(path: Path | None) -> str | None:
    import hashlib

    try:
        return None if path is None else hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def check_dxf_ifc_match(ctx: Any) -> Check:
    """Element by element: every IFC furniture object is drawn in the DXF at the same place and size with the same
    height label and type, nothing is drawn in the DXF that the IFC does not have, every opening has its DXF symbol."""
    from shapely.strtree import STRtree

    from samcloud.assistant.quality.indoor import furniture_tokens

    if ctx.project is None:
        raise Skip("no project directory")
    level_dir = ctx.project / "products" / "bim" / str(ctx.scope)
    try:
        export = json.loads((level_dir / "export.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Skip("no IFC export yet") from None
    path, _info = _dxf_path(ctx)
    expected = export.get("plan_model_sha256")
    if expected and ctx.plan_file is not None and _sha256(ctx.plan_file) != expected:
        raise Skip("the IFC export was made from another plan_model.json: measured again after the next export")
    if ctx.plan_file is not None and (mtime(path) or 0.0) < (mtime(ctx.plan_file) or 0.0) - 1.0:
        ctx.notes.append("the DXF export is older than plan_model.json: dxf_ifc_match compares the last exports")
    dxf = read_dxf_objects(path)
    ifc = _ifc_furniture(ctx)
    if not ifc and not dxf["shapes"]:
        raise Skip("neither the IFC nor the DXF has furniture")
    shapes = dxf["shapes"]
    tree = STRtree([s["geometry"] for s in shapes]) if shapes else None
    by_xdata = {s["id"]: s for s in shapes if s["id"]}
    texts = [t for t in dxf["texts"] if t["text"].strip()]
    findings: list[dict[str, Any]] = []
    used: set[int] = set()
    walls_m = ctx.wall_union
    if walls_m is not None:
        from shapely import affinity

        walls_m = affinity.scale(walls_m, xfact=1.0 / ctx.upm, yfact=1.0 / ctx.upm, origin=(0.0, 0.0)).buffer(0.08)
    # the same entity twice in the DXF (overlapping lines: a patch drew it again)
    seen: dict[Any, int] = {}
    duplicates = 0
    for index, shape in enumerate(shapes):
        first = seen.setdefault(shape["key"], index)
        if first != index:
            duplicates += 1
            used.add(index)
    if duplicates:
        findings.append({"ids": ["dxf-duplicates"], "kind": "dxf_duplicate", "count": duplicates,
                         "text": f"{duplicates} furniture entities are drawn twice on top of each other in the DXF"})
    # every object label of the DXF (a text with a height "h=...") belongs to one IFC object: the one named by its
    # element id (XDATA; stacked objects such as a hob under a wall cabinet share one spot), else the one containing
    # it, else the nearest within 0.15 m (the smaller one on a tie)
    owner: dict[str, list[int]] = {}
    ifc_ids = {row["id"] for row in ifc}
    for k, text in enumerate(texts):
        if not _HEIGHT_PATTERN.search(text["text"]):
            continue
        if text.get("id") in ifc_ids:
            owner.setdefault(str(text["id"]), []).append(k)
            continue
        point = _point(text["xy"])
        best = None
        for row in ifc:
            distance = row["polygon"].distance(point)
            if distance <= 0.15 and (best is None or (distance, row["polygon"].area) < best[0]):
                best = ((distance, row["polygon"].area), row["id"])
        if best is not None:
            owner.setdefault(best[1], []).append(k)
    for row in ifc:
        polygon = row["polygon"]
        problems: list[str] = []
        best_iou, best_index = 0.0, None
        if row["id"] in by_xdata:
            candidate = by_xdata[row["id"]]["geometry"]
            best_index = shapes.index(by_xdata[row["id"]])
            best_iou = float(polygon.intersection(candidate.buffer(0)).area / max(polygon.union(candidate.buffer(0)).area, 1e-9)) if candidate.area > 0 else 0.0
        elif tree is not None:
            for index in tree.query(polygon.buffer(0.1)):
                geometry = shapes[int(index)]["geometry"]
                if geometry.area <= 0:
                    continue
                iou = float(polygon.intersection(geometry).area / max(polygon.union(geometry).area, 1e-9))
                if shapes[int(index)]["type"] == "INSERT":  # a block symbol: same place and similar size is a match
                    ratio = geometry.area / max(polygon.area, 1e-9)
                    if geometry.centroid.distance(polygon.centroid) <= 0.5 and 0.2 <= ratio <= 5.0:
                        iou = max(iou, 0.75)
                if iou > best_iou:
                    best_iou, best_index = iou, int(index)
        if best_index is not None:
            used.add(best_index)
        if (best_index is None or best_iou < 0.6) and tree is not None:
            # an outline drawn as lines (the front line of a kitchen run): the lines follow its visible edge (the edges
            # against a wall are not drawn)
            near_lines = [int(i) for i in tree.query(polygon.buffer(0.05)) if shapes[int(i)]["geometry"].area <= 0]
            if near_lines:
                from shapely.ops import unary_union

                drawn = unary_union([shapes[i]["geometry"] for i in near_lines]).buffer(0.05)
                visible = polygon.exterior if walls_m is None else polygon.exterior.difference(walls_m)
                share = float(visible.intersection(drawn).length / max(visible.length, 1e-9)) if visible.length > 0 else 1.0
                if share >= 0.6:
                    best_iou = max(best_iou, 0.6)
                    used.update(near_lines)
        if best_index is None and best_iou < 0.2 or best_iou < 0.2:
            drawn = tree is not None and any(shapes[int(i)]["geometry"].intersects(polygon) for i in tree.query(polygon))
            problems.append("drawn only as loose lines in the DXF" if drawn else "missing in the DXF")
        elif best_iou < 0.6:
            problems.append(f"DXF outline differs in place/size (IoU {best_iou:.2f})")
        near = [texts[k] for k in owner.get(row["id"], [])]
        heights = [float(m.group(1).replace(",", ".")) for t in near for m in [_HEIGHT_PATTERN.search(t["text"])] if m]
        if heights and row["top_m"] is not None:
            closest = min(heights, key=lambda value: abs(value - row["top_m"]))
            if abs(closest - row["top_m"]) > 0.05:
                problems.append(f"DXF label h={closest:.2f} but IFC top {row['top_m']:.2f} m")
        mine = _family(furniture_tokens(_Probe(row["label"], row["semantic"])))
        labelled = _family(set().union(*[furniture_tokens(_Probe(t["text"], "")) for t in near])) if near else set()
        if mine and labelled and not mine & labelled:
            problems.append(f"DXF names it {', '.join(sorted(labelled))}, IFC {', '.join(sorted(mine))}")
        if problems:
            findings.append({"ids": [row["id"]], "kind": "furniture", "problems": problems, "iou": round(best_iou, 2),
                             "text": f"{row['id']} ({row['label']}): " + "; ".join(problems)})
    furniture_union = hanging_union = None
    if ifc:
        from shapely.ops import unary_union

        furniture_union = unary_union([row["polygon"].buffer(0.1) for row in ifc])
        hanging = [row["polygon"].buffer(0.1) for row in ifc if (row["bottom_m"] or 0.0) >= 1.0]
        hanging_union = unary_union(hanging) if hanging else None
    extra = 0
    for index, shape in enumerate(shapes):
        if index in used or furniture_union is None:
            continue
        geometry = shape["geometry"]
        probe = geometry.representative_point() if geometry.area > 0 else geometry.interpolate(0.5, normalized=True)
        # upper-cabinet layers belong to hanging objects (a leftover of a deleted upper cabinet over the base run counts)
        zone = hanging_union if "OBEN" in shape["layer"] or "UPPER" in shape["layer"] else furniture_union
        if zone is not None and (zone.contains(probe) or (shape["type"] == "INSERT" and zone.intersects(geometry))):
            continue  # a block symbol only has to touch its object (its insert point is not its centre)
        extra += 1
        x, y = probe.x, probe.y
        findings.append({"ids": [shape["id"] or f"dxf-{shape['layer']}-{index}"], "kind": "dxf_only", "layer": shape["layer"],
                         "xy": [round(x, 2), round(y, 2)], "text": f"DXF {shape['type'].lower()} on {shape['layer']} at ({x:.2f}, {y:.2f}) has no IFC object"})
    openings = [o for o in ctx.plan.openings if str(o.kind) in ("door", "window", "passage")]
    missing_openings = []
    for opening in openings:
        centre = np.asarray(opening.center, float) / ctx.upm
        reach = max(float(opening.width_m or 0.8), 0.5) / 2.0 + 0.3
        if not any(float(np.linalg.norm(o["xy"] - centre)) <= reach or o["id"] == str(opening.id) for o in dxf["openings"]):
            if str(opening.kind) != "passage":
                missing_openings.append(str(opening.id))
    for opening_id in missing_openings:
        findings.append({"ids": [opening_id], "kind": "opening", "text": f"{opening_id} has no door/window symbol in the DXF"})
    priority = {"dxf_only": 0, "dxf_duplicate": 1, "opening": 2, "furniture": 3}
    findings.sort(key=lambda f: (priority.get(f["kind"], 3), "missing" not in f["text"] and "loose" not in f["text"]))
    total = len(ifc) + len(openings) + extra + (1 if duplicates else 0)
    bad = len({f["ids"][0] for f in findings})
    score = ratio_score(bad, max(total, 1))
    details = ("DXF and IFC agree element by element" if not findings else
               f"{bad} DXF/IFC difference(s): " + "; ".join(f["text"] for f in findings[:6])
               + " -- DXF and IFC come from the same plan model: fix the model, then export both again")
    return result("indoor.dxf_ifc_match", score, not findings, details, [f["ids"][0] for f in findings],
                  metrics={"ifc_furniture": len(ifc), "dxf_shapes": len(shapes), "openings": len(openings), "dxf_only": extra,
                           "differences": bad, "findings": findings[:20]})


_KITCHEN_FAMILY = {"stove", "kitchen_sink", "kitchen_unit", "fridge"}


def _family(tokens: set[str]) -> set[str]:
    """Kitchen parts are one family (the run label "Kitchen" over the hob is no type mismatch)."""
    return {"kitchen" if token in _KITCHEN_FAMILY else token for token in tokens}


class _Probe:
    def __init__(self, label: str, semantic: str) -> None:
        self.label, self.semantic_label, self.catalogue_kind = label, semantic, ""


def _point(xy: np.ndarray) -> Any:
    from shapely.geometry import Point

    return Point(float(xy[0]), float(xy[1]))


__all__ = ["check_dxf_ifc_match", "check_furniture_overlap", "check_kitchen_plausible", "read_dxf_objects", "roles"]
