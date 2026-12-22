# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Checks for complete tree records, clean terrain triangles and complete IFC / DXF attributes.

* ``outdoor.tree_attributes_complete`` -- every tree has trunk position, trunk diameter, trunk height, crown base, crown
  diameter, crown height, total height, category and the source of each value; the values are plausible (trunk
  0.05..2 m, crown >= trunk, trunk + crown height = total height) and the stylised IFC body (trunk cylinder, crown) has
  exactly these dimensions (within 2 cm).
* ``outdoor.tin_slivers`` -- no needle / sliver triangles in the terrain TIN (minimum interior angle below 1 deg on a
  surface that is not a vertical step face).
* ``outdoor.export_attributes_complete`` -- every attribute of every outdoor element (params, evidence, status) is in
  the IFC (property / quantity of its product) and the important ones are in the DXF (block attribute, SAMCLOUD_ATTR
  XDATA, label or geometry), see :mod:`samcloud.outdoor_model.attributes`.  Needs the written ``outdoor.ifc`` /
  ``outdoor.dxf`` of the project.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.assistant.quality.common import Skip, result
from samcloud.assistant.quality.model import Check

GEOMETRY_TOLERANCE_M = 0.02
SLIVER_MIN_ANGLE_DEG = 1.0
SLIVER_STEEP_NZ = 0.3          # faces steeper than this (|n_z| below) are step / wall faces, not slivers
SLIVER_MAX_SHARE = 0.002       # passes with at most 0.2 % sliver triangles
TREE_REQUIRED = ("Stamm_LV95_E", "Stamm_LV95_N", "Stammdurchmesser_m", "Stammhoehe_m", "Kronenansatzhoehe_m", "Kronendurchmesser_m",
                 "Kronenhoehe_m", "Gesamthoehe_m", "Kategorie", "Quelle_Stammdurchmesser", "Quelle_Kronendurchmesser", "Quelle_Hoehe",
                 "Quelle_Kronenansatz", "Kronenform", "Plausibel")


# ----------------------------------------------------------------------------- trees


def tree_geometry(params: Any) -> dict[str, float]:
    """Dimensions of the stylised IFC tree body built from ``params`` (:func:`shapes.stylised_tree`, in memory)."""
    import ifcopenshell

    from samcloud.bim.core.ifc import shapes

    ifc = ifcopenshell.file(schema="IFC4")
    trunk, crown = shapes.stylised_tree(ifc, tuple(params.trunk_xy), float(params.base_z), float(params.height), float(params.crown_diameter),
                                        float(params.trunk_diameter), params.crown_shape or "ellipsoid", params.crown_base_z,
                                        tuple(params.crown_offset or (0.0, 0.0)), getattr(params, "crown_profile", None))
    tv = np.asarray(trunk.Coordinates.CoordList, dtype=float)
    cv = np.asarray(crown.Coordinates.CoordList, dtype=float)
    tc = tv[:, :2].mean(axis=0)
    cc = (cv[:, :2].max(axis=0) + cv[:, :2].min(axis=0)) / 2.0
    return {"trunk_diameter": 2.0 * float(np.hypot(*(tv[:, :2] - tc).T).max()),
            "trunk_height": float(cv[:, 2].min() - tv[:, 2].min()),            # visible trunk: terrain to crown base
            "crown_diameter": 2.0 * float(np.hypot(*(cv[:, :2] - cc).T).max()),
            "crown_height": float(np.ptp(cv[:, 2])), "height": float(cv[:, 2].max() - tv[:, 2].min()),
            "crown_base": float(cv[:, 2].min() - tv[:, 2].min())}


def tree_record(element: Any) -> dict[str, Any]:
    """One tree: the pset values, missing required fields, plausibility findings and pset-vs-geometry deviations."""
    from samcloud.bim.core.ifc.outdoor_props import tree_plausibility, tree_props

    pset, _ = tree_props(element, (0.0, 0.0, 0.0))
    missing = [key for key in TREE_REQUIRED if key not in pset or pset[key] is None or isinstance(pset[key], str) and key.endswith("_m")]
    geometry = tree_geometry(element.params)
    pairs = {"trunk_diameter": "Stammdurchmesser_m", "trunk_height": "Stammhoehe_m", "crown_diameter": "Kronendurchmesser_m",
             "crown_height": "Kronenhoehe_m", "height": "Gesamthoehe_m", "crown_base": "Kronenansatzhoehe_m"}
    deviations = {key: round(abs(geometry[key] - float(pset[name])), 4) for key, name in pairs.items()
                  if isinstance(pset.get(name), (int, float))}
    return {"id": element.id, "name": element.name, "pset": pset, "missing": missing, "issues": tree_plausibility(element.params),
            "deviations": deviations, "geometry_ok": all(v <= GEOMETRY_TOLERANCE_M for v in deviations.values())}


def tree_table(elements: list[Any]) -> list[dict[str, Any]]:
    """Per tree (sorted by name): trunk diameter, trunk height, crown diameter, crown height, total height and sources."""
    from samcloud.bim.core.model import TreeElement

    rows = []
    for element in elements:
        if not isinstance(element, TreeElement):
            continue
        rec = tree_record(element)
        p = rec["pset"]
        rows.append({"tree": element.name, "trunk_d_m": p.get("Stammdurchmesser_m"), "trunk_d_source": p.get("Quelle_Stammdurchmesser"),
                     "trunk_h_m": p.get("Stammhoehe_m"), "crown_d_m": p.get("Kronendurchmesser_m"), "crown_d_source": p.get("Quelle_Kronendurchmesser"),
                     "crown_w_x_m": p.get("Kronenbreite_X_m"), "crown_w_y_m": p.get("Kronenbreite_Y_m"), "crown_h_m": p.get("Kronenhoehe_m"),
                     "crown_base_source": p.get("Quelle_Kronenansatz"), "total_h_m": p.get("Gesamthoehe_m"), "shape": p.get("Kronenform"),
                     "shape_source": p.get("Quelle_Kronenform"), "plausible": p.get("Plausibel"), "geometry_ok": rec["geometry_ok"],
                     "max_geometry_deviation_m": max(rec["deviations"].values()) if rec["deviations"] else None, "missing": rec["missing"]})
    return sorted(rows, key=lambda r: str(r["tree"]))


def check_tree_attributes_complete(ctx: Any) -> Check:
    trees = ctx.of("tree")
    if not trees:
        raise Skip("no trees")
    bad, findings = [], []
    worst = 0.0
    for element in trees:
        rec = tree_record(element)
        worst = max([worst, *rec["deviations"].values()])
        problems = ([f"missing {', '.join(rec['missing'])}"] if rec["missing"] else []) + rec["issues"] + \
            ([f"IFC body differs by {max(rec['deviations'].values()):.3f} m"] if not rec["geometry_ok"] else [])
        if problems:
            bad.append(element.id)
            findings.append(f"{element.name}: {'; '.join(problems)}")
    score = 1.0 - len(bad) / len(trees)
    details = (f"{len(trees)} trees: all fields present and plausible, IFC body = Pset (max {worst:.3f} m)" if not findings
               else "; ".join(findings[:6]))
    return result("outdoor.tree_attributes_complete", score, not findings, details, bad,
                  metrics={"trees": len(trees), "incomplete": len(bad), "max_geometry_deviation_m": round(worst, 4)})


# ----------------------------------------------------------------------------- terrain slivers


def tin_slivers(vertices: Any, triangles: Any, *, min_angle_deg: float = SLIVER_MIN_ANGLE_DEG) -> dict[str, Any]:
    """Sliver / needle triangles of a TIN: smallest interior angle (3D) below ``min_angle_deg`` on a face that is not a
    steep step / wall face.  Returns counts, share and the indices."""
    v = np.asarray(vertices, dtype=float).reshape(-1, 3)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(t) == 0:
        return {"triangles": 0, "slivers": 0, "share": 0.0, "indices": []}
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    cross = np.cross(b - a, c - a)
    norm = np.linalg.norm(cross, axis=1)
    nz = np.abs(cross[:, 2]) / np.maximum(norm, 1e-15)
    edges = [np.linalg.norm(b - c, axis=1), np.linalg.norm(c - a, axis=1), np.linalg.norm(a - b, axis=1)]
    longest = np.maximum.reduce(edges)
    # smallest angle: opposite the shortest edge; sin(alpha) = 2 * area / (product of the two adjacent edges)
    lengths = np.sort(np.stack(edges, axis=1), axis=1)
    sin_min = norm / np.maximum(lengths[:, 1] * lengths[:, 2], 1e-15)
    angle = np.degrees(np.arcsin(np.clip(sin_min, 0.0, 1.0)))
    degenerate = norm <= 1e-12
    sliver = (angle < float(min_angle_deg)) & (nz >= SLIVER_STEEP_NZ) & (longest > 0.05) & ~degenerate
    idx = np.flatnonzero(sliver)
    return {"triangles": int(len(t)), "slivers": int(len(idx)), "share": float(len(idx) / len(t)), "degenerate": int(degenerate.sum()),
            "indices": idx.tolist(), "min_angle_p1_deg": float(np.percentile(angle[~degenerate], 1)) if (~degenerate).any() else None}


def check_tin_slivers(ctx: Any) -> Check:
    terrains = ctx.of("terrain")
    meshes = [(e, e.params.vertices, e.params.triangles) for e in terrains if getattr(e.params, "triangles", None)]
    if not meshes:
        raise Skip("no terrain TIN")
    total = slivers = degenerate = 0
    bad = []
    for element, vertices, triangles in meshes:
        info = tin_slivers(vertices, triangles)
        total += info["triangles"]
        slivers += info["slivers"]
        degenerate += info["degenerate"]
        if info["slivers"]:
            bad.append(element.id)
    share = slivers / total if total else 0.0
    score = max(0.0, 1.0 - share / (5 * SLIVER_MAX_SHARE))
    passed = share <= SLIVER_MAX_SHARE
    details = f"{slivers} of {total} terrain triangles are slivers (< {SLIVER_MIN_ANGLE_DEG} deg), {share:.2%}" + \
        ("" if passed else f" -- above {SLIVER_MAX_SHARE:.1%}")
    return result("outdoor.tin_slivers", score if not passed else 1.0, passed, details, bad,
                  metrics={"triangles": total, "slivers": slivers, "share": round(share, 5), "degenerate": degenerate})


# ----------------------------------------------------------------------------- export attributes


def _ifc_products(ifc: Any) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    by_guid = {p.GlobalId: p for p in ifc.by_type("IfcRoot") if getattr(p, "GlobalId", None)}
    by_tag: dict[str, list[Any]] = defaultdict(list)
    for product in ifc.by_type("IfcProduct"):
        tag = str(getattr(product, "Tag", "") or "")
        if tag:
            by_tag[tag].append(product)
    return by_guid, by_tag


def _ifc_names(products: list[Any]) -> set[str]:
    import ifcopenshell.util.element as element_util

    names: set[str] = set()
    for product in products:
        for pset in element_util.get_psets(product).values():
            names.update(key for key, value in pset.items() if key != "id" and value is not None)
        if getattr(product, "Representation", None) is not None:
            names.add("@geom")
    return names


def _dxf_index(dxf_path: Path) -> dict[str, dict[str, Any]]:
    import ezdxf

    from samcloud.dxf.writer import read_element_attributes

    index: dict[str, dict[str, Any]] = defaultdict(lambda: {"keys": set(), "geom": False, "label": False})
    for entity in ezdxf.readfile(str(dxf_path)).modelspace():
        try:
            values = [str(tag.value) for tag in entity.get_xdata("SAMCLOUD")]
        except Exception:  # noqa: BLE001 - untagged entity
            continue
        if not values or not values[0]:
            continue
        row = index[values[0]]
        row["keys"].update(read_element_attributes(entity))
        kind = entity.dxftype()
        if kind in ("TEXT", "MTEXT"):
            row["label"] = True
        else:
            row["geom"] = True
        if kind == "INSERT":
            for attrib in entity.attribs:
                if str(attrib.dxf.text).strip() not in ("", "n/a"):
                    row["keys"].add(attrib.dxf.tag)
                    if not attrib.is_invisible:
                        row["label"] = True
    return index


def _related_keys(element_id: str, keys: Any) -> list[str]:
    """The element id and its derived keys (``<id>-roof``, ``<id>-gutter``, roof slab ids ``<id>-...``)."""
    return [key for key in keys if key == element_id or key.startswith(f"{element_id}-")]


def export_attribute_coverage(scene: Any, ifc_path: Any, dxf_path: Any) -> dict[str, Any]:
    """Per element type: model attributes found in the IFC (``ifc_covered`` / ``ifc_total``) and important attributes in
    the DXF (``dxf_covered`` / ``dxf_total``, over the elements drawn in the DXF), with the missing names."""
    import ifcopenshell

    from samcloud.outdoor_model.attributes import GEOM, LABEL, SPEC, ifc_names, model_attributes
    from samcloud.outdoor_model.element_ids import ifc_guid

    from samcloud.bim.core.ifc.outdoor_props import local_property_name

    local = getattr(scene.settings.crs, "name", None) == "LOCAL"
    ifc = ifcopenshell.open(str(ifc_path))
    by_guid, by_tag = _ifc_products(ifc)
    dxf = _dxf_index(Path(dxf_path))
    elements = list(scene.elements.values())
    fillings: dict[str, Any] = {}
    for element in elements:
        opening_id = getattr(getattr(element, "params", None), "opening_id", None)
        if opening_id:
            fillings[str(opening_id)] = element
    rows: dict[str, dict[str, Any]] = {}
    for element in elements:
        type_name = type(element).__name__
        spec = SPEC.get(type_name)
        category = spec.category if spec else type_name
        row = rows.setdefault(category, {"elements": 0, "ifc_total": 0, "ifc_covered": 0, "ifc_missing": Counter(), "unmapped": Counter(),
                                         "dxf_elements": 0, "dxf_total": 0, "dxf_covered": 0, "dxf_missing": Counter(), "no_ifc_product": 0,
                                         "helpers": 0})
        if (getattr(element, "evidence", None) or {}).get("host_only"):
            row["helpers"] += 1  # a host wall of the openings: built into the building facade, not an exported object
            continue
        row["elements"] += 1
        products = [by_guid[g] for g in [ifc_guid(element.id)] if g in by_guid]
        for key in _related_keys(element.id, by_tag):
            products.extend(p for p in by_tag[key] if p not in products)
        filling = fillings.get(element.id)
        if filling is not None:  # an opening: its filling (window / door) carries its dimensions
            guid = ifc_guid(filling.id)
            if guid in by_guid:
                products.append(by_guid[guid])
        if not products:
            row["no_ifc_product"] += 1
        names = _ifc_names(products)
        attributes = model_attributes(element)
        if type_name in ("WindowElement", "DoorElement"):
            opening = scene.elements.get(element.params.opening_id)
            if opening is not None:
                attributes.update({k: v for k, v in model_attributes(opening).items() if k in ("width", "height", "sill_height")})
        internal = spec.internal if spec else ()
        for attribute in attributes:
            if attribute in internal:
                continue
            wanted = ifc_names(type_name, attribute)
            if wanted and local:
                wanted = tuple(local_property_name(name) for name in wanted)
            row["ifc_total"] += 1
            if wanted is None:
                row["unmapped"][attribute] += 1
                row["ifc_missing"][attribute] += 1
            elif any((name == GEOM and "@geom" in names) or name in names for name in wanted):
                row["ifc_covered"] += 1
            else:
                row["ifc_missing"][attribute] += 1
        keys = _related_keys(element.id, dxf)
        if not keys or spec is None:
            continue
        drawn = {"keys": set(), "geom": False, "label": False}
        for key in keys:
            drawn["keys"] |= dxf[key]["keys"]
            drawn["geom"] |= dxf[key]["geom"]
            drawn["label"] |= dxf[key]["label"]
        row["dxf_elements"] += 1
        for attribute, wanted in spec.dxf.items():
            if attribute not in attributes and attribute not in ("width", "height", "sill_height"):
                continue
            row["dxf_total"] += 1
            ok = any((name == GEOM and drawn["geom"]) or (name == LABEL and drawn["label"]) or name in drawn["keys"] for name in wanted)
            if ok:
                row["dxf_covered"] += 1
            else:
                row["dxf_missing"][attribute] += 1
    out: dict[str, Any] = {}
    for category, row in sorted(rows.items()):
        out[category] = {**{k: v for k, v in row.items() if not isinstance(v, Counter)},
                         "ifc_share": round(row["ifc_covered"] / row["ifc_total"], 4) if row["ifc_total"] else 1.0,
                         "dxf_share": round(row["dxf_covered"] / row["dxf_total"], 4) if row["dxf_total"] else 1.0,
                         "ifc_missing": dict(row["ifc_missing"]), "unmapped": dict(row["unmapped"]), "dxf_missing": dict(row["dxf_missing"])}
    return out


def _export_paths(ctx: Any) -> tuple[Path, Path] | None:
    project = getattr(ctx, "project", None)
    if project is None:
        return None
    env = Path(project) / "products" / "environment"
    ifc, dxf = env / "outdoor.ifc", env / "outdoor.dxf"
    return (ifc, dxf) if ifc.is_file() and dxf.is_file() else None


def check_export_attributes_complete(ctx: Any) -> Check:
    paths = _export_paths(ctx)
    if paths is None:
        raise Skip("no outdoor.ifc / outdoor.dxf written yet")
    coverage = export_attribute_coverage(ctx.scene, *paths)
    ifc_total = sum(r["ifc_total"] for r in coverage.values())
    ifc_ok = sum(r["ifc_covered"] for r in coverage.values())
    dxf_total = sum(r["dxf_total"] for r in coverage.values())
    dxf_ok = sum(r["dxf_covered"] for r in coverage.values())
    ifc_share = ifc_ok / ifc_total if ifc_total else 1.0
    dxf_share = dxf_ok / dxf_total if dxf_total else 1.0
    findings = [f"{cat}: IFC missing {', '.join(sorted(r['ifc_missing']))}" for cat, r in coverage.items() if r["ifc_missing"]] + \
        [f"{cat}: DXF missing {', '.join(sorted(r['dxf_missing']))}" for cat, r in coverage.items() if r["dxf_missing"]]
    details = (f"IFC {ifc_share:.1%} of {ifc_total} model attributes, DXF {dxf_share:.1%} of {dxf_total} important attributes"
               + ("" if not findings else " -- " + "; ".join(findings[:6])))
    return result("outdoor.export_attributes_complete", 0.7 * ifc_share + 0.3 * dxf_share, not findings, details, (),
                  metrics={"ifc_share": round(ifc_share, 4), "dxf_share": round(dxf_share, 4), "per_type": coverage})


FUNCTIONS = {
    "outdoor.tree_attributes_complete": check_tree_attributes_complete,
    "outdoor.tin_slivers": check_tin_slivers,
    "outdoor.export_attributes_complete": check_export_attributes_complete,
}

__all__ = ["FUNCTIONS", "check_export_attributes_complete", "check_tin_slivers", "check_tree_attributes_complete",
           "export_attribute_coverage", "tin_slivers", "tree_geometry", "tree_record", "tree_table"]
