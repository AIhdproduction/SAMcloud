# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Unmodelled point clusters: what the point cloud shows and the model does not contain (G9).

Indoor: points of the object classes (loose items, furniture, appliances, sanitary) and of the class wall that no
modelled element explains (furniture footprint + 5 cm within its height band, a wall band + 5 cm, a ceiling object) are
rasterised (5 cm), grown into connected clusters and kept from a minimum size on.  Each cluster gets its box, height
range, classes, the instance labels of the classified cloud, the room it lies in (none = outside every room: a mirror
reflection or the outside?), the nearest element and, for object clusters, a ready ``add_furniture`` call.

Outdoor: building / roof points outside every building (an unmodelled structure), fence / garden-wall / curb points far
from every element of that kind, and vehicles that stand in a hole of the ground surface (from the instance list of the
classified cloud; the fix is ``fill_pavement_under``).

Ids are ``U001`` .. ordered by size; they are stable for one model + cloud (the list is cached by the adapter stamp).
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from samcloud.assistant.dossier.adapters import INDOOR_OBJECT_CLASSES, OUTDOOR_BUILDING_CODES, Adapter, Item, short_hash

LOGGER = logging.getLogger(__name__)

INDOOR_CELL_M = 0.05
INDOOR_MIN_POINTS = 250
INDOOR_MIN_AREA_M2 = 0.03
INDOOR_WALL_MIN_POINTS = 400
EXPLAIN_MARGIN_M = 0.05
OUTDOOR_CELL_M = 0.5
OUTDOOR_MIN_AREA_M2 = 4.0
OUTDOOR_LINE_CELL_M = 0.25
OUTDOOR_LINE_MIN_M = 2.0
MAX_CLUSTERS = 40
_CACHE: dict[str, list[dict[str, Any]]] = {}


def _r(value: float, digits: int = 3) -> float:
    return float(round(float(value), digits))


def _components(cells: np.ndarray) -> list[np.ndarray]:
    """Connected components (8-neighbourhood) of integer cells (N, 2); index arrays into ``cells``."""
    from scipy import ndimage

    if not len(cells):
        return []
    lo = cells.min(axis=0)
    shifted = cells - lo
    grid = np.zeros(tuple(shifted.max(axis=0) + 1), dtype=bool)
    grid[shifted[:, 0], shifted[:, 1]] = True
    labels, count = ndimage.label(grid, structure=np.ones((3, 3), dtype=bool))
    ids = labels[shifted[:, 0], shifted[:, 1]]
    order = np.argsort(ids, kind="stable")
    bounds = np.searchsorted(ids[order], np.arange(1, count + 2))
    return [order[bounds[k]:bounds[k + 1]] for k in range(count) if bounds[k + 1] > bounds[k]]


def _rectangle(xy: np.ndarray) -> np.ndarray:
    from shapely.geometry import MultiPoint

    hull = MultiPoint([tuple(p) for p in xy]).convex_hull
    rect = hull.minimum_rotated_rectangle if hull.geom_type == "Polygon" else hull.buffer(0.05).minimum_rotated_rectangle
    return np.asarray(rect.exterior.coords, dtype=float)[:-1]


def _explained_indoor(adapter: Adapter, xyz: np.ndarray, codes: np.ndarray) -> np.ndarray:
    import shapely

    explained = np.zeros(len(xyz), dtype=bool)
    for item in adapter.items():
        if item.kind not in ("furniture", "wall", "ceiling_object", "opening"):
            continue
        polygon = item.polygon().buffer(EXPLAIN_MARGIN_M)
        x0, y0, x1, y1 = polygon.bounds
        near = (~explained) & (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1)
        if item.z is not None and item.kind in ("furniture", "ceiling_object"):
            near &= (xyz[:, 2] >= item.z[0] - EXPLAIN_MARGIN_M) & (xyz[:, 2] <= item.z[1] + EXPLAIN_MARGIN_M)
        index = np.flatnonzero(near)
        if len(index):
            inside = shapely.contains_xy(polygon, xyz[index, 0], xyz[index, 1])
            explained[index[inside]] = True
    return explained


def _kind_guess(labels: list[str]) -> str | None:
    try:
        from samcloud.assistant.evidence import FURNITURE_KINDS
    except Exception:  # noqa: BLE001 - no guess
        return None
    for label in labels:
        text = str(label or "").strip().lower()
        if not text:
            continue
        for key, spec in FURNITURE_KINDS.items():
            names = {key, str(spec.semantic_label).lower(), str(spec.label_en).lower(), *[a.lower() for a in spec.aliases]}
            if text in names:
                return key
    return None


def indoor_clusters(adapter: Adapter) -> list[dict[str, Any]]:
    cloud = adapter.cloud
    if cloud is None:
        return []
    storey = (adapter.storey() or (0.0, 2.6))[1]
    every = cloud.select(None)
    heights = cloud.height_m(every)
    codes_all = np.asarray(cloud.cls[every], dtype=np.int64)
    objects = np.isin(codes_all, np.asarray(INDOOR_OBJECT_CLASSES)) & (heights >= 0.05) & (heights <= storey - 0.12)
    walls = (codes_all == 2) & (heights >= 0.4) & (heights <= storey - 0.25)
    index = every[objects | walls]
    if not len(index):
        return []
    xyz = cloud.xyz_m(index)
    codes = np.asarray(cloud.cls[index], dtype=np.int64)
    explained = _explained_indoor(adapter, xyz, codes)
    index, xyz, codes = index[~explained], xyz[~explained], codes[~explained]
    if not len(index):
        return []
    from samcloud.assistant.review_tools_rooms import _room_polygon_m

    rooms = []
    for room in adapter.model.rooms:
        try:
            polygon = _room_polygon_m(adapter.model, room)
        except Exception:  # noqa: BLE001 - a room without outline
            polygon = None
        if polygon is not None:
            rooms.append((room.id, str(room.name), polygon))
    found: list[dict[str, Any]] = []
    for group_name, mask, min_points in (("object", codes != 2, INDOOR_MIN_POINTS), ("wall", codes == 2, INDOOR_WALL_MIN_POINTS)):
        sel = np.flatnonzero(mask)
        if len(sel) < min_points:
            continue
        cells = np.floor(xyz[sel, :2] / INDOOR_CELL_M).astype(np.int64)
        unique, inverse = np.unique(cells, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        instance_of = np.asarray(cloud.instance[index], dtype=np.int64)
        for component in _components(unique):
            members = sel[np.isin(inverse, component)]
            area = len(component) * INDOOR_CELL_M ** 2
            if len(members) < min_points or area < INDOOR_MIN_AREA_M2:
                continue
            # one cluster per instance of the classified cloud (a desk, a chair), the rest of the component as one more
            parts: list[np.ndarray] = []
            if group_name == "object":
                ids, counts = np.unique(instance_of[members], return_counts=True)
                rest = np.ones(len(members), dtype=bool)
                for identifier, count in zip(ids, counts):
                    if identifier > 0 and count >= min_points:
                        mask = instance_of[members] == identifier
                        parts.append(members[mask])
                        rest &= ~mask
                if parts and int(rest.sum()) >= min_points:
                    parts.append(members[rest])
            for part in parts or [members]:
                part_area = len(np.unique(np.floor(xyz[part, :2] / INDOOR_CELL_M).astype(np.int64), axis=0)) * INDOOR_CELL_M ** 2
                if part_area < INDOOR_MIN_AREA_M2:
                    continue
                found.append(_indoor_row(adapter, cloud, index[part], xyz[part], codes[part], group_name, part_area, rooms))
    found.sort(key=lambda row: -row["points"])
    return found[:MAX_CLUSTERS]


def _indoor_row(adapter: Adapter, cloud: Any, index: np.ndarray, xyz: np.ndarray, codes: np.ndarray, group: str,
                area: float, rooms: list[tuple[str, str, Any]]) -> dict[str, Any]:
    from shapely.geometry import Point

    ring = _rectangle(xyz[:, :2])
    z0, z1 = float(np.percentile(xyz[:, 2], 2)), float(np.percentile(xyz[:, 2], 98))
    values, counts = np.unique(codes, return_counts=True)
    order = np.argsort(-counts)[:4]
    classes = {adapter.class_name(int(values[i])): _r(counts[i] / len(codes), 2) for i in order}
    labels: list[str] = []
    instances = np.asarray(cloud.instance[index], dtype=np.int64)
    present = instances > 0
    instance_rows = []
    if present.any():
        ids, icounts = np.unique(instances[present], return_counts=True)
        for k in np.argsort(-icounts)[:3]:
            label = cloud.instance_label(int(ids[k]))
            instance_rows.append({"id": int(ids[k]), "label": label, "share": _r(icounts[k] / len(index), 2)})
            if label:
                labels.append(label)
    centre = xyz[:, :2].mean(axis=0)
    room = next((room_id for room_id, _name, polygon in rooms if polygon.buffer(0.05).contains(Point(*centre))), None)
    nearest, distance = None, math.inf
    from shapely.geometry import Polygon as _Polygon

    cluster_poly = _Polygon(ring) if len(ring) >= 3 else Point(*centre).buffer(0.05)
    for item in adapter.items():
        if item.kind in ("room",):
            continue
        d = float(item.polygon().distance(cluster_poly))
        if d < distance:
            nearest, distance = item.id, d
    row: dict[str, Any] = {"group": group, "points": int(len(index)), "area_m2": _r(area, 2),
                           "box": {"x": [_r(xyz[:, 0].min(), 2), _r(xyz[:, 0].max(), 2)],
                                   "y": [_r(xyz[:, 1].min(), 2), _r(xyz[:, 1].max(), 2)], "z": [_r(z0, 2), _r(z1, 2)]},
                           "ring": [[_r(x, 3), _r(y, 3)] for x, y in ring], "classes": classes}
    if instance_rows:
        row["instances"] = instance_rows
    row["room"] = room
    if room is None:
        row["warning"] = "outside every room: mirror reflection, a view through a window or a missing room?"
    if nearest is not None:
        row["nearest"] = {"id": nearest, "distance_m": _r(distance, 2)}
    if group == "object":
        kind = _kind_guess(labels)
        call = {"tool": "add_furniture", "box": row["box"], "kind": kind or "<kind from the photos>"}
        row["suggested_fix"] = [call]
    else:
        row["note"] = ("wall points no wall explains: a missing wall (add_wall / extend_wall), a wall at the wrong "
                       "place (align_walls_to_line / move_wall) or curtain folds / a wardrobe front classified as wall")
    return row


def _mesh_union(element: Any) -> Any:
    try:
        from samcloud.assistant.domains.outdoor_edits import mesh_footprint

        return mesh_footprint(element)
    except Exception:  # noqa: BLE001 - no outline
        return None


def outdoor_clusters(adapter: Adapter) -> list[dict[str, Any]]:
    import shapely
    from shapely.ops import unary_union

    cloud = adapter.cloud
    found: list[dict[str, Any]] = []
    scene = adapter.model
    from samcloud.assistant.domains.outdoor_edits import kind_of

    by_kind: dict[str, list[Any]] = {}
    for element in scene.elements.values():
        by_kind.setdefault(kind_of(element), []).append(element)
    if cloud is not None and len(cloud.xyz):
        footprints = [fp for fp in (_mesh_union(e) for e in by_kind.get("building", [])) if fp is not None]
        buildings = unary_union(footprints).buffer(0.75) if footprints else None
        mask = np.isin(cloud.classes, np.asarray(OUTDOOR_BUILDING_CODES))
        xyz = cloud.xyz[mask]
        if len(xyz) and buildings is not None:
            xyz = xyz[~shapely.contains_xy(buildings, xyz[:, 0], xyz[:, 1])]
        if len(xyz):
            cells = np.floor(xyz[:, :2] / OUTDOOR_CELL_M).astype(np.int64)
            unique, inverse = np.unique(cells, axis=0, return_inverse=True)
            inverse = np.asarray(inverse).reshape(-1)
            for component in _components(unique):
                area = len(component) * OUTDOOR_CELL_M ** 2
                if area < OUTDOOR_MIN_AREA_M2:
                    continue
                pts = xyz[np.isin(inverse, component)]
                found.append(_outdoor_row(adapter, pts, "structure", area,
                                          "building / roof points outside every building: an unmodelled structure "
                                          "(shed, carport, canopy, wall) or a building part the model misses"))
        from samcloud.assistant.review_tools_outdoor import LINE_CODES

        for kind, code in LINE_CODES.items():
            mask = cloud.classes == code
            pts = cloud.xyz[mask]
            if not len(pts):
                continue
            lines = [e.params.axis for e in by_kind.get(kind, []) if getattr(e.params, "axis", None)]
            if lines:
                union = unary_union([shapely.linestrings([(float(q[0]), float(q[1])) for q in axis]) for axis in lines]).buffer(0.6)
                pts = pts[~shapely.contains_xy(union, pts[:, 0], pts[:, 1])]
            if len(pts) < 20:
                continue
            cells = np.floor(pts[:, :2] / OUTDOOR_LINE_CELL_M).astype(np.int64)
            unique, inverse = np.unique(cells, axis=0, return_inverse=True)
            inverse = np.asarray(inverse).reshape(-1)
            for component in _components(unique):
                members = pts[np.isin(inverse, component)]
                extent = float(np.linalg.norm(members[:, :2].max(axis=0) - members[:, :2].min(axis=0)))
                if extent < OUTDOOR_LINE_MIN_M or len(members) < 20:
                    continue
                found.append(_outdoor_row(adapter, members, kind, len(component) * OUTDOOR_LINE_CELL_M ** 2,
                                          f"{kind.replace('_', ' ')} points {extent:.1f} m long that no {kind.replace('_', ' ')} "
                                          "explains: a missing piece or a gap between two pieces (close_fence_gap / merge)"))
    found.extend(vehicle_holes(adapter))
    found.sort(key=lambda row: -row.get("area_m2", 0.0))
    return found[:MAX_CLUSTERS]


def _outdoor_row(adapter: Adapter, xyz: np.ndarray, group: str, area: float, note: str) -> dict[str, Any]:
    ring = _rectangle(xyz[:, :2])
    centre = xyz[:, :2].mean(axis=0)
    return {"group": group, "points": int(len(xyz)), "area_m2": _r(area, 1), "centre": adapter.out_xy(centre),
            "z_ln02": [adapter.out_z(float(np.percentile(xyz[:, 2], 2))), adapter.out_z(float(np.percentile(xyz[:, 2], 98)))],
            "ring": [adapter.out_xy(p) for p in ring], "_ring_local": [[_r(x), _r(y)] for x, y in ring],
            "_z_local": [_r(float(np.percentile(xyz[:, 2], 2))), _r(float(np.percentile(xyz[:, 2], 98)))], "note": note}


def vehicle_holes(adapter: Adapter) -> list[dict[str, Any]]:
    """Vehicles whose footprint is not carried by the ground surface (a gap, a pavement hole, a wrong fill), from the
    quality check of the scene (read only)."""
    try:
        from samcloud.assistant.quality.outdoor import OutdoorContext, vehicle_footprints
    except Exception:  # noqa: BLE001 - the quality package is optional
        return []
    try:
        ctx = OutdoorContext(adapter.model, project=adapter.project)
        vehicles = vehicle_footprints(ctx)
        surface = ctx.surface
    except Exception:  # noqa: BLE001 - no vehicles / georeference
        return []
    if surface is None:
        return []
    rows = []
    for name, footprint in vehicles:
        try:
            coverage = float(footprint.intersection(surface).area / max(footprint.area, 1e-9))
        except Exception:  # noqa: BLE001 - invalid geometry
            continue
        hole = 0.0
        for element in ctx.of("pavement"):
            polygon = ctx.pavement_polygons.get(element.id)
            if polygon is None or not polygon.buffer(1.0).intersects(footprint):
                continue
            from shapely.geometry import Polygon
            from shapely.ops import unary_union

            parts = [polygon] if polygon.geom_type == "Polygon" else list(getattr(polygon, "geoms", []))
            filled = unary_union([Polygon(p.exterior) for p in parts if p.geom_type == "Polygon"])
            uncovered = footprint.intersection(filled).difference(ctx.pavement_union)
            hole = max(hole, float(uncovered.area / max(footprint.area, 1e-9)))
        if coverage >= 0.95 and hole <= 0.3:
            continue
        centre = np.asarray(footprint.centroid.coords[0])
        ring = np.asarray(footprint.exterior.coords, dtype=float)[:-1]
        rows.append({"group": "vehicle_hole", "vehicle": name, "area_m2": _r(footprint.area, 1),
                     "surface_coverage": _r(coverage, 2), "pavement_hole_share": _r(hole, 2),
                     "centre": adapter.out_xy(centre), "ring": [adapter.out_xy(p) for p in ring],
                     "_ring_local": [[_r(x), _r(y)] for x, y in ring], "_z_local": None,
                     "note": "the ground surface stops under this vehicle: the road / sidewalk must continue under it",
                     "suggested_fix": [{"tool": "fill_pavement_under",
                                        "polygon": [adapter.out_xy(p) for p in np.asarray(footprint.buffer(0.3).exterior.coords)[:-1]]}]})
    return rows


def canopy_candidates(adapter: Adapter) -> list[dict[str, Any]]:
    """Optional outdoor canopy candidates stored on buildings as rows for the dossier tools.

    The detector deliberately leaves these candidates out of IFC and DXF. Their dossier is therefore opt-in and
    presents the measured outline, heights and evidence without changing the scene.
    """
    if adapter.kind != "outdoor" or not bool(getattr(adapter, "canopy_candidates", False)):
        return []
    try:
        from samcloud.assistant.domains.outdoor_edits import kind_of
    except Exception:  # noqa: BLE001 - optional outdoor domain
        return []
    rows: list[dict[str, Any]] = []
    for building in adapter.model.elements.values():
        if kind_of(building) != "building":
            continue
        candidates = getattr(building.params, "canopy_candidates", None) or []
        for number, candidate in enumerate(candidates, start=1):
            if not isinstance(candidate, dict):
                continue
            ring = np.asarray(candidate.get("outline") or [], dtype=float)
            if ring.ndim != 2 or len(ring) < 3 or ring.shape[1] < 2:
                continue
            try:
                top_z = float(candidate.get("top_z"))
            except (TypeError, ValueError):
                continue
            thickness = float(candidate.get("thickness", 0.2) or 0.2)
            underside = float(candidate.get("underside_z", top_z - thickness) or top_z - thickness)
            candidate_id = str(candidate.get("id") or f"{building.id}-canopy-candidate-{number}")
            local_ring = ring[:, :2]
            public_ring = [adapter.out_xy(point) for point in local_ring]
            row = {
                "id": candidate_id,
                "group": "canopy_candidate",
                "type": "canopy candidate",
                "building_id": building.id,
                "points": int((candidate.get("evidence") or {}).get("top_points", 0) or 0),
                "area_m2": _r(float(candidate.get("area_m2", 0.0) or 0.0), 2),
                "centre": adapter.out_xy(local_ring.mean(axis=0)),
                "ring": public_ring,
                "z_ln02": [adapter.out_z(underside), adapter.out_z(top_z)],
                "top_z_ln02": adapter.out_z(top_z),
                "clearance_m": _r(float(candidate.get("clearance_m", 0.0) or 0.0), 3),
                "slope_deg": _r(float(candidate.get("slope_deg", 0.0) or 0.0), 2),
                "reason": str(candidate.get("reason") or "unproven canopy candidate"),
                "evidence": dict(candidate.get("evidence") or {}),
                "suggested_fix": [{"tool": "set_roof_part", "target": building.id,
                                   "params": {"polygon": public_ring, "top_z": adapter.out_z(top_z)}}],
                "_ring_local": [[_r(x), _r(y)] for x, y in local_ring],
                "_z_local": [_r(underside), _r(top_z)],
            }
            row["note"] = (f"canopy candidate beside {building.id}: {row['reason']}; inspect the dossier, then confirm "
                           "with set_roof_part or reject it")
            rows.append(row)
    return rows


def canopy_candidate_item(adapter: Adapter, row: dict[str, Any]) -> Item:
    """The dossier item of one optional canopy-candidate row."""
    ring = np.asarray(row["_ring_local"], dtype=float)
    z = tuple(row["_z_local"])
    return Item(str(row["id"]), "canopy_candidate", "canopy candidate", str(row["id"]), ring, z,
                signature=short_hash({key: value for key, value in row.items() if not key.startswith("_")}), extra=dict(row))


def unmodelled_clusters(adapter: Adapter, *, refresh: bool = False) -> list[dict[str, Any]]:
    """The cluster rows of the model (cached per model + inputs); ids U001.. by size."""
    key = short_hash([adapter.kind, adapter.stamp(), [item.signature for item in adapter.items()]])
    if not refresh and key in _CACHE:
        return _CACHE[key]
    try:
        rows = indoor_clusters(adapter) if adapter.kind == "indoor" else outdoor_clusters(adapter)
    except Exception as error:  # noqa: BLE001 - no clusters is a valid answer
        LOGGER.warning("dossier: unmodelled clusters failed (%s: %s)", type(error).__name__, error)
        rows = []
    for number, row in enumerate(rows, start=1):
        row["id"] = f"U{number:03d}"
    _CACHE.clear()
    _CACHE[key] = rows
    return rows


def cluster_item(adapter: Adapter, row: dict[str, Any]) -> Item:
    """The dossier item of one cluster row (domain frame)."""
    if adapter.kind == "indoor":
        ring = np.asarray(row["ring"], dtype=float)
        z = tuple(row["box"]["z"]) if row.get("box") else None
    else:
        ring = np.asarray(row["_ring_local"], dtype=float)
        z = tuple(row["_z_local"]) if row.get("_z_local") else None
    return Item(str(row["id"]), "cluster", f"unmodelled {row.get('group')}", str(row["id"]), ring, z,
                signature=short_hash({k: v for k, v in row.items() if not k.startswith("_")}), extra=dict(row))


def public_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if not key.startswith("_")}


__all__ = ["canopy_candidate_item", "canopy_candidates", "cluster_item", "indoor_clusters", "outdoor_clusters", "public_row",
           "unmodelled_clusters", "vehicle_holes"]
