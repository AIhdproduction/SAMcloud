# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor quality checks that compare the site model with the classified working cloud (Pruefsumme v2).

* ``outdoor.roof_fit``               roof faces on the roof points; roof structures / girders and canopies are modelled
* ``outdoor.building_closed_bottom`` every building is a closed solid (bottom faces, no open edges; base slab in the IFC)
* ``outdoor.facade_windows``         window points on a facade -> modelled windows there
* ``outdoor.fence_continuity``       fence bottom on the ground while the top continues; no gaps inside a fence line
* ``outdoor.pavement_boundary_fit``  road / sidewalk / path / terrain areas follow their classes, smooth boundaries

plus :func:`hole_structures` for ``outdoor.surface_no_holes`` (a hole with high unclassified / building points is
probably an unmodelled structure: a hint, not a penalty).

Read-only.  The cloud is :class:`samcloud.assistant.domains.outdoor_cloud.OutdoorCloud` (local metres, LAS codes, cached
per project); a project without it skips the cloud checks.  Findings carry element ids and numbers in
``metrics["findings"]`` for the object dossiers.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from samcloud.assistant.quality.common import Skip, mtime, result
from samcloud.assistant.quality.model import Check

# LAS codes of the outdoor cloud (config/classes.json "outdoor" + refined roof classes)
UNCLASSIFIED = 1
GROUND_CODES = (2, 3, 11, 71, 73, 82, 83)
ROAD_CODES = (11, 82)
SIDEWALK_CODES = (73,)
PATH_CODES = (83,)
TERRAIN_CODES = (2, 3)
ROOF_CODES = (
    6,
    144,
    145,
    109,
    110,
)  # building, inclined / flat roof, beam (girders), steel structure
ROOF_ONLY_CODES = (144, 145, 109, 110)
WINDOW_CODE = 104
FENCE_CODE = 77
STRUCTURE_CODES = (UNCLASSIFIED, 6, 72, 105, 108, 109, 110, 144, 145, 180)
MOVABLE_CODES = (91, 151)

ROOF_CELL_M = 0.5
ROOF_TOLERANCE_M = 0.5
ROOF_GOOD_SHARE = 0.10  # up to 10 % of the roof cells may deviate (edges, antennas)
ROOF_ZERO_SHARE = 0.40
CANOPY_REACH_M = 6.0
CANOPY_MIN_M2 = 4.0
FENCE_STEP_M = 0.5
FENCE_GAP_M = 0.15
SURFACE_CELL_M = 0.5
BOUNDARY_TOLERANCE_M = 0.5
MIN_MISFIT_M2 = 3.0


def cloud_of(ctx: Any) -> Any:
    cloud = getattr(ctx, "cloud", None)
    if cloud is None:
        raise Skip("no classified working cloud of the site")
    return cloud


def _kind(element: Any) -> str:
    kind = getattr(element, "kind", "")
    return str(getattr(kind, "value", kind))


def _mesh(element: Any) -> tuple[np.ndarray, np.ndarray] | None:
    from samcloud.assistant.quality.outdoor import _mesh as mesh

    return mesh(element)


def _roof_outline(
    vertices: np.ndarray, triangles: np.ndarray, roles: np.ndarray
) -> Any:
    """2D union of the role-2 (roof / overhang / fascia) triangles projected to XY; None without usable roof faces.

    The roof outline includes a modelled overhang slab (its top and soffit cover the eave band, fascia projects to
    zero-area lines and is dropped); this is the outline the measured roof must fill, not the ground / facade footprint.
    """
    from samcloud.assistant.quality.outdoor import _triangles_union

    if len(roles) != len(triangles) or not np.any(roles == 2):
        return None
    return _triangles_union(vertices, triangles[roles == 2])


def _points(
    cloud: Any,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    codes: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(xyz, classes) of the cloud points in the box (the cloud is sorted by x)."""
    lo = int(np.searchsorted(cloud.xyz[:, 0], x0, side="left"))
    hi = int(np.searchsorted(cloud.xyz[:, 0], x1, side="right"))
    xyz, classes = cloud.xyz[lo:hi], cloud.classes[lo:hi]
    mask = (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1)
    if codes is not None:
        mask &= np.isin(classes, np.asarray(codes, dtype=classes.dtype))
    return xyz[mask], classes[mask]


def _grid_max(
    xy: np.ndarray,
    z: np.ndarray,
    origin: np.ndarray,
    cell: float,
    shape: tuple[int, int],
    q: float = 95.0,
    min_points: int = 3,
) -> np.ndarray:
    """Per-cell q-percentile of z (NaN where a cell has fewer than ``min_points`` points)."""
    out = np.full(shape, np.nan)
    if len(z) == 0:
        return out
    ij = np.floor((xy - origin) / cell).astype(np.int64)
    ok = (
        (ij[:, 0] >= 0)
        & (ij[:, 1] >= 0)
        & (ij[:, 0] < shape[0])
        & (ij[:, 1] < shape[1])
    )
    ij, z = ij[ok], z[ok]
    if len(z) == 0:
        return out
    key = ij[:, 0] * shape[1] + ij[:, 1]
    order = np.lexsort((z, key))
    key, z = key[order], z[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]
    for start, end in zip(starts, ends):
        if end - start >= min_points:
            index = start + int(round((end - start - 1) * q / 100.0))
            out.flat[key[start]] = z[index]
    return out


def _raster_roof(
    vertices: np.ndarray,
    triangles: np.ndarray,
    origin: np.ndarray,
    cell: float,
    shape: tuple[int, int],
) -> np.ndarray:
    """Highest roof z at every cell centre (NaN outside the roof faces)."""
    out = np.full(shape, np.nan)
    for tri in triangles:
        a, b, c = vertices[tri]
        lo = np.floor(
            (np.minimum(np.minimum(a[:2], b[:2]), c[:2]) - origin) / cell
        ).astype(int)
        hi = np.floor(
            (np.maximum(np.maximum(a[:2], b[:2]), c[:2]) - origin) / cell
        ).astype(int)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, np.array(shape) - 1)
        if np.any(hi < lo):
            continue
        ii, jj = np.meshgrid(
            np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij"
        )
        px = origin[0] + (ii + 0.5) * cell
        py = origin[1] + (jj + 0.5) * cell
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-12:
            continue
        w1 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / det
        w2 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / det
        w3 = 1.0 - w1 - w2
        inside = (w1 >= -1e-9) & (w2 >= -1e-9) & (w3 >= -1e-9)
        if not np.any(inside):
            continue
        z = w1 * a[2] + w2 * b[2] + w3 * c[2]
        current = out[ii[inside], jj[inside]]
        out[ii[inside], jj[inside]] = np.where(
            np.isnan(current), z[inside], np.maximum(current, z[inside])
        )
    return out


# ---------------------------------------------------------------------------------------------------------- roofs


def check_roof_fit(ctx: Any) -> Check:
    """Roof faces against the roof points (0.5 m cells, 95th percentile of building / roof / girder points): at most
    10 % of a roof deviates more than 0.5 m.  The roof outline is the 2D union of the role-2 (roof / overhang) faces;
    roof points outside every roof outline next to a building (canopies) count as unmodelled roof -- points over the
    modelled overhang lie inside its roof outline and therefore count as modelled."""
    from shapely.ops import unary_union

    cloud = cloud_of(ctx)
    buildings = [b for b in ctx.of("building") if _mesh(b) is not None]
    if not buildings:
        raise Skip("the scene has no buildings")
    footprints = ctx.building_footprints
    roof_outlines: dict[str, Any] = {}
    for building in buildings:
        mesh = _mesh(building)
        if mesh is None:
            continue
        vertices, triangles = mesh
        roles = np.asarray(
            getattr(building.params, "face_roles", None) or [2] * len(triangles)
        )
        outline = _roof_outline(vertices, triangles, roles)
        if outline is None or outline.is_empty:
            outline = footprints.get(building.id)
        if outline is not None and not outline.is_empty:
            roof_outlines[building.id] = outline
    all_roofs = unary_union(list(roof_outlines.values())) if roof_outlines else None
    findings: list[dict[str, Any]] = []
    values: list[float] = []
    weights: list[float] = []
    stats: dict[str, Any] = {}
    for building in buildings:
        vertices, triangles = _mesh(building)
        roles = np.asarray(
            getattr(building.params, "face_roles", None) or [2] * len(triangles)
        )
        if len(roles) != len(triangles) or not np.any(roles == 2):
            continue
        outline = roof_outlines.get(building.id)
        if outline is None or outline.area < 4.0:
            continue
        x0, y0, x1, y1 = outline.bounds
        origin = np.array([x0, y0])
        shape = (
            max(1, int(math.ceil((x1 - x0) / ROOF_CELL_M))),
            max(1, int(math.ceil((y1 - y0) / ROOF_CELL_M))),
        )
        model = _raster_roof(
            vertices, triangles[roles == 2], origin, ROOF_CELL_M, shape
        )
        xyz, _classes = _points(cloud, x0, x1, y0, y1, ROOF_CODES)
        measured = _grid_max(xyz[:, :2], xyz[:, 2], origin, ROOF_CELL_M, shape)
        # only cells well inside the roof outline (eaves cells mix facade and roof points)
        import shapely

        ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
        cx, cy = (
            origin[0] + (ii + 0.5) * ROOF_CELL_M,
            origin[1] + (jj + 0.5) * ROOF_CELL_M,
        )
        core = outline.buffer(-0.75)
        inside = (
            shapely.contains_xy(core, cx, cy)
            if not core.is_empty
            else np.zeros(shape, dtype=bool)
        )
        both = inside & np.isfinite(model) & np.isfinite(measured)
        if both.sum() < 8:
            continue
        dz = measured[both] - model[both]
        above = float(np.mean(dz > ROOF_TOLERANCE_M))
        below = float(np.mean(dz < -ROOF_TOLERANCE_M))
        share = above + below
        coverage = float(both.sum() / max(inside.sum(), 1))
        score = max(
            0.0,
            min(
                1.0,
                1.0 - (share - ROOF_GOOD_SHARE) / (ROOF_ZERO_SHARE - ROOF_GOOD_SHARE),
            ),
        )
        area = float(outline.area)
        values.append(score)
        weights.append(area)
        stats[building.id] = {
            "share": round(share, 3),
            "above": round(above, 3),
            "below": round(below, 3),
            "rmse": round(float(np.sqrt(np.mean(np.clip(dz, -3, 3) ** 2))), 2),
            "coverage": round(coverage, 2),
        }
        if share > ROOF_GOOD_SHARE:
            reason = (
                "points above the roof (roof structures, girders or a higher roof part not modelled)"
                if above >= below
                else "the roof lies above its points (a lower roof part or a slope not modelled)"
            )
            findings.append(
                {
                    "ids": [building.id],
                    "kind": "roof",
                    "share": round(share, 3),
                    "above": round(above, 3),
                    "below": round(below, 3),
                    "text": f"{building.id}: {share * 100:.0f} % of the roof deviates > {ROOF_TOLERANCE_M:.1f} m from its points ({reason})",
                }
            )
    if not values:
        raise Skip("no roof with enough roof points")
    # canopies: roof / girder points outside every roof outline, next to a building, clearly above the building base
    canopy_area = 0.0
    if all_roofs is not None:
        from samcloud.assistant.quality.indoor_fit import _components

        for building in buildings:
            outline = roof_outlines.get(building.id)
            if outline is None:
                continue
            vertices, _triangles = _mesh(building)
            base = float(np.min(vertices[:, 2]))
            zone = outline.buffer(CANOPY_REACH_M).difference(all_roofs.buffer(0.5))
            modelled = [
                np.asarray(item.get("outline") or [], dtype=float)
                for item in (getattr(building.params, "canopies", None) or [])
            ]
            modelled = [ring for ring in modelled if len(ring) >= 3]
            if (
                modelled and not zone.is_empty
            ):  # canopies modelled on the building (params.canopies, samcloud.buildings.canopies)
                from shapely.geometry import Polygon as _Polygon

                zone = zone.difference(
                    unary_union([_Polygon(ring[:, :2]) for ring in modelled]).buffer(
                        0.3
                    )
                )
            if zone.is_empty:
                continue
            x0, y0, x1, y1 = zone.bounds
            xyz, _classes = _points(cloud, x0, x1, y0, y1, ROOF_ONLY_CODES)
            if len(xyz) == 0:
                continue
            import shapely

            keep = (xyz[:, 2] > base + 2.0) & shapely.contains_xy(
                zone, xyz[:, 0], xyz[:, 1]
            )
            xyz = xyz[keep]
            if len(xyz) < 20:
                continue
            cells, counts = np.unique(
                np.floor(xyz[:, :2] / ROOF_CELL_M).astype(np.int64),
                axis=0,
                return_counts=True,
            )
            cells = cells[counts >= 3]
            for component in _components(cells):
                area = len(component) * ROOF_CELL_M**2
                if area < CANOPY_MIN_M2:
                    continue
                canopy_area += area
                cx, cy = (component.mean(axis=0) + 0.5) * ROOF_CELL_M
                findings.append(
                    {
                        "ids": [building.id],
                        "kind": "canopy",
                        "area_m2": round(area, 1),
                        "xy": [round(float(cx), 1), round(float(cy), 1)],
                        "text": f"{building.id}: {area:.0f} m2 of roof points next to it (canopy / roof part) are not modelled "
                        f"(e={cx + ctx.origin[0]:.1f} n={cy + ctx.origin[1]:.1f})",
                    }
                )
    roof_area = float(sum(weights))
    score = float(np.average(values, weights=weights)) * (
        1.0 - min(0.5, canopy_area / max(roof_area, 1e-9) * 2.0)
    )
    ids = sorted({f["ids"][0] for f in findings})
    details = (
        "every roof lies on its points"
        if not findings
        else "; ".join(f["text"] for f in findings[:6])
        + " -- add roof faces / parts (flat + gable, structures, canopies) where the points are"
    )
    return result(
        "outdoor.roof_fit",
        score,
        not findings,
        details,
        ids,
        metrics={
            "buildings": len(values),
            "canopy_m2": round(canopy_area, 1),
            "roofs": stats,
            "findings": findings[:20],
        },
    )


# ------------------------------------------------------------------------------------------------ closed bottom


def _open_edges(vertices: np.ndarray, triangles: np.ndarray) -> tuple[int, float]:
    """(number, length) of the mesh edges with only one face (after welding vertices within 2 mm)."""
    if len(triangles) == 0:
        return 0, 0.0
    key = np.round(vertices / 0.002).astype(np.int64)
    _unique, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    welded = np.zeros((inverse.max() + 1, 3))
    welded[inverse] = vertices
    faces = inverse[triangles]
    edges = np.sort(
        np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
    )
    edges = edges[edges[:, 0] != edges[:, 1]]
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    single = unique[counts == 1]
    length = (
        float(np.linalg.norm(welded[single[:, 0]] - welded[single[:, 1]], axis=1).sum())
        if len(single)
        else 0.0
    )
    return int(len(single)), length


def _ifc_base_slabs(ctx: Any) -> tuple[int, int] | None:
    """(buildings, buildings with a BASESLAB) of the exported outdoor IFC, None without a usable export."""
    if ctx.project is None:
        return None
    path = ctx.project / "products" / "environment" / "outdoor.ifc"
    if not path.is_file():
        return None
    try:
        import ifcopenshell
        import ifcopenshell.util.element as element_util

        model = ifcopenshell.open(str(path))
    except Exception:  # noqa: BLE001 - no ifcopenshell / unreadable file: only the scene is judged
        return None
    if (
        ctx.scene_file is not None
        and (mtime(path) or 0.0) < (mtime(ctx.scene_file) or 0.0) - 1.0
    ):
        ctx.notes.append(
            "the outdoor IFC is older than the scene: building_closed_bottom reads the last export"
        )
    buildings = model.by_type("IfcBuilding")
    slabs = [
        slab
        for slab in model.by_type("IfcSlab")
        if str(getattr(slab, "PredefinedType", "") or "") == "BASESLAB"
    ]
    closed = 0
    for building in buildings:
        parts = (
            element_util.get_decomposition(building)
            if hasattr(element_util, "get_decomposition")
            else []
        )
        if any(part in slabs for part in parts):
            closed += 1
    # base slabs placed in the storey instead of under the building: one per building is enough
    return len(buildings), max(closed, min(len(slabs), len(buildings)))


def check_building_closed_bottom(ctx: Any) -> Check:
    buildings = [b for b in ctx.of("building") if _mesh(b) is not None]
    if not buildings:
        raise Skip("the scene has no buildings")
    findings: list[dict[str, Any]] = []
    values: list[float] = []
    for building in buildings:
        vertices, triangles = _mesh(building)
        roles = np.asarray(
            getattr(building.params, "face_roles", None) or [1] * len(triangles)
        )
        footprint = ctx.building_footprints.get(building.id)
        if footprint is None or footprint.area <= 0:
            continue
        bottom = None
        if len(roles) == len(triangles) and np.any(roles == 0):
            from samcloud.assistant.quality.outdoor import _triangles_union

            bottom = _triangles_union(vertices, triangles[roles == 0])
        cover = (
            0.0
            if bottom is None or bottom.is_empty
            else float(bottom.intersection(footprint).area / footprint.area)
        )
        # open edges are judged on solids with facades (a roof-and-ground sketch without walls is no solid yet)
        count, length = (
            _open_edges(vertices, triangles)
            if len(roles) == len(triangles) and np.any(roles == 1)
            else (0, 0.0)
        )
        perimeter = float(footprint.length)
        value = min(1.0, cover / 0.95) * max(0.0, 1.0 - length / max(perimeter, 1e-9))
        values.append(value)
        problems = []
        if cover < 0.95:
            problems.append(f"bottom covers {cover * 100:.0f} % of the footprint")
        if length > 0.05 * perimeter:
            problems.append(f"{count} open edges ({length:.1f} m)")
        if problems:
            findings.append(
                {
                    "ids": [building.id],
                    "kind": "scene",
                    "bottom_cover": round(cover, 3),
                    "open_edges_m": round(length, 1),
                    "text": f"{building.id}: " + ", ".join(problems),
                }
            )
    if not values:
        raise Skip("no building with a footprint")
    score = float(np.mean(values))
    exported = _ifc_base_slabs(ctx)
    if exported is not None and exported[0] > 0 and exported[1] < exported[0]:
        missing = exported[0] - exported[1]
        score *= exported[1] / exported[0] * 0.5 + 0.5
        findings.append(
            {
                "ids": ["outdoor.ifc"],
                "kind": "ifc",
                "buildings": exported[0],
                "base_slabs": exported[1],
                "text": f"the exported IFC closes {exported[1]} of {exported[0]} buildings with a base slab ({missing} open at the bottom)",
            }
        )
    ids = [f["ids"][0] for f in findings]
    details = (
        "every building is closed at the bottom"
        if not findings
        else "; ".join(f["text"] for f in findings[:6])
        + " -- close the building with a bottom face / base slab along its wall bottoms"
    )
    return result(
        "outdoor.building_closed_bottom",
        score,
        not findings,
        details,
        ids,
        metrics={
            "buildings": len(values),
            "ifc": None
            if exported is None
            else {"buildings": exported[0], "base_slabs": exported[1]},
            "findings": findings[:20],
        },
    )


# --------------------------------------------------------------------------------------------------------- windows


def _modelled_windows(ctx: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    """(min xyz, max xyz) of every modelled window: facade windows (WindowElement -> OpeningElement -> host wall, the
    structure of the drone pipeline and of the add_window op), other scene elements of kind window / IfcWindow and
    windows stored on a building (params.windows / params.openings)."""
    boxes: list[tuple[np.ndarray, np.ndarray]] = []

    def add(points: Any) -> None:
        try:
            array = np.asarray(points, dtype=float).reshape(
                -1, 3 if np.asarray(points).shape[-1] == 3 else 2
            )
        except (TypeError, ValueError):
            return
        if len(array) == 0 or not np.all(np.isfinite(array)):
            return
        if array.shape[1] == 2:
            array = np.column_stack((array, np.zeros(len(array))))
            lo, hi = array.min(axis=0), array.max(axis=0)
            lo[2], hi[2] = -1e9, 1e9
        else:
            lo, hi = array.min(axis=0), array.max(axis=0)
        boxes.append((lo, hi))

    for element in ctx.scene.elements.values():
        kind = _kind(element)
        if (
            kind != "window"
            and str(getattr(element, "ifc_class", "") or "") != "IfcWindow"
        ):
            continue
        mesh = _mesh(element)
        if mesh is not None:
            add(mesh[0])
            continue
        params = getattr(element, "params", None)
        for name in ("outline", "footprint", "polygon", "corners"):
            value = getattr(params, name, None)
            if value:
                add(value)
                break
        else:
            centre = (
                getattr(params, "center", None)
                or getattr(params, "position", None)
                or getattr(params, "origin", None)
            )
            if centre is not None:
                width = float(getattr(params, "width", 1.0) or 1.0)
                height = float(getattr(params, "height", 1.2) or 1.2)
                c = np.asarray(centre, float).reshape(-1)
                if len(c) >= 3:
                    boxes.append(
                        (
                            c[:3] - np.array([width / 2, width / 2, height / 2]),
                            c[:3] + np.array([width / 2, width / 2, height / 2]),
                        )
                    )
                elif len(c) == 2:
                    boxes.append(
                        (
                            np.array([c[0] - width / 2, c[1] - width / 2, -1e9]),
                            np.array([c[0] + width / 2, c[1] + width / 2, 1e9]),
                        )
                    )
    try:  # facade windows of the drone pipeline and of add_window: WindowElement -> OpeningElement -> host wall (one structure)
        from samcloud.outdoor_model.buildings import facade_window_records

        for record in facade_window_records(ctx.scene.elements.values()):
            xy = np.asarray([record["p0"], record["p1"]], dtype=float)
            boxes.append(
                (
                    np.array([*xy.min(axis=0), float(record["sill_z"])]),
                    np.array([*xy.max(axis=0), float(record["head_z"])]),
                )
            )
    except Exception:  # noqa: BLE001 - a scene without that structure keeps the generic boxes
        pass
    for building in ctx.of("building"):
        for name in ("windows", "openings"):
            for item in getattr(building.params, name, None) or []:
                value = (
                    item.get("outline") or item.get("corners") or item.get("vertices")
                    if isinstance(item, dict)
                    else getattr(item, "outline", None)
                )
                if value:
                    add(value)
    return boxes


def check_facade_windows(ctx: Any) -> Check:
    """Window points (class 104) on the facades of a building (within 1.5 m outside / 1 m inside its outline, above the
    base) form window clusters; every cluster needs a modelled window."""
    import shapely
    from scipy import ndimage

    cloud = cloud_of(ctx)
    buildings = [b for b in ctx.of("building") if b.id in ctx.building_footprints]
    if not buildings:
        raise Skip("the scene has no buildings")
    windows = _modelled_windows(ctx)
    movable = None
    try:
        from samcloud.assistant.quality.outdoor import vehicle_footprints
        from shapely.ops import unary_union

        movable = unary_union(
            [shape.buffer(0.8) for _name, shape in vehicle_footprints(ctx)]
        )
    except Exception:  # noqa: BLE001 - no vehicles known: nothing to exclude
        movable = None
    findings: list[dict[str, Any]] = []
    evidence_total = covered_total = 0
    per_building: dict[str, Any] = {}
    voxel = 0.4
    for building in buildings:
        footprint = ctx.building_footprints[building.id]
        vertices, _triangles = _mesh(building)
        base, top = float(np.min(vertices[:, 2])), float(np.max(vertices[:, 2]))
        ring = footprint.buffer(1.5).difference(footprint.buffer(-1.0))
        x0, y0, x1, y1 = ring.bounds
        xyz, _classes = _points(cloud, x0, x1, y0, y1, (WINDOW_CODE,))
        if len(xyz) < 30:
            continue
        keep = (
            shapely.contains_xy(ring, xyz[:, 0], xyz[:, 1])
            & (xyz[:, 2] > base + 0.3)
            & (xyz[:, 2] < top + 0.5)
        )
        if movable is not None and not movable.is_empty:
            keep &= ~shapely.contains_xy(movable, xyz[:, 0], xyz[:, 1])
        xyz = xyz[keep]
        if len(xyz) < 30:
            continue
        ijk = np.floor(xyz / voxel).astype(np.int64)
        lo = ijk.min(axis=0)
        shape = tuple(int(v) for v in ijk.max(axis=0) - lo + 1)
        if shape[0] * shape[1] * shape[2] > 30_000_000:
            continue
        grid = np.zeros(shape, dtype=np.int32)
        np.add.at(grid, tuple((ijk - lo).T), 1)
        labels, count = ndimage.label(
            grid >= 2, structure=np.ones((3, 3, 3), dtype=int)
        )
        clusters = []
        for label in range(1, count + 1):
            cells = np.argwhere(labels == label)
            points = int(grid[labels == label].sum())
            if points < 30:
                continue
            c_lo = (cells.min(axis=0) + lo) * voxel
            c_hi = (cells.max(axis=0) + lo + 1) * voxel
            if (
                max(c_hi[0] - c_lo[0], c_hi[1] - c_lo[1]) < 0.4
                or c_hi[2] - c_lo[2] < 0.4
            ):
                continue
            clusters.append((c_lo, c_hi, points))
        if not clusters:
            continue
        covered = 0
        for c_lo, c_hi, _points_n in clusters:
            if any(
                np.all(w_lo[:2] <= c_hi[:2] + 0.5)
                and np.all(w_hi[:2] >= c_lo[:2] - 0.5)
                and w_lo[2] <= c_hi[2] + 0.5
                and w_hi[2] >= c_lo[2] - 0.5
                for w_lo, w_hi in windows
            ):
                covered += 1
        evidence_total += len(clusters)
        covered_total += covered
        per_building[building.id] = {"evidence": len(clusters), "covered": covered}
        if covered < len(clusters):
            findings.append(
                {
                    "ids": [building.id],
                    "kind": "windows",
                    "evidence": len(clusters),
                    "modelled": covered,
                    "examples": [
                        {
                            "min": [round(float(v), 1) for v in c[0]],
                            "max": [round(float(v), 1) for v in c[1]],
                            "points": c[2],
                        }
                        for c in clusters[:5]
                    ],
                    "text": f"{building.id}: {len(clusters) - covered} of {len(clusters)} window clusters in the points have no modelled window",
                }
            )
    if evidence_total == 0:
        raise Skip("no window points on the facades")
    score = covered_total / evidence_total
    findings.sort(key=lambda f: -(f["evidence"] - f["modelled"]))
    details = (
        f"all {evidence_total} window clusters on the facades are modelled"
        if not findings
        else f"{evidence_total - covered_total} of {evidence_total} window clusters on the facades have no window: "
        + "; ".join(f["text"] for f in findings[:5])
        + " -- add IfcWindow in the facade (and the window rectangle on the DXF facade line)"
    )
    return result(
        "outdoor.facade_windows",
        score,
        not findings,
        details,
        [f["ids"][0] for f in findings],
        metrics={
            "evidence": evidence_total,
            "modelled": covered_total,
            "modelled_windows": len(windows),
            "buildings": per_building,
            "findings": findings[:20],
        },
    )


# ---------------------------------------------------------------------------------------------------------- fences


def _ground_z(cloud: Any, x: float, y: float, radius: float = 0.7) -> float | None:
    xyz, _classes = _points(
        cloud, x - radius, x + radius, y - radius, y + radius, GROUND_CODES
    )
    if len(xyz) < 5:
        return None
    near = (xyz[:, 0] - x) ** 2 + (xyz[:, 1] - y) ** 2 <= radius * radius
    if near.sum() < 5:
        return None
    return float(np.percentile(xyz[near, 2], 20))


def _is_railing(element: Any) -> bool:
    evidence = element.evidence or {}
    return (
        bool(evidence.get("railing"))
        or str(evidence.get("base_reference", "")) in ("roof", "manual")
        or any(
            word in str(element.name or "").lower() for word in ("geländer", "railing")
        )
    )


def check_fence_continuity(ctx: Any) -> Check:
    """Along every ground fence (0.5 m stations) the bottom edge stays within 15 cm of the ground while the fence
    continues; two pieces of one fence line do not leave a gap where fence points continue."""
    from shapely.geometry import LineString

    cloud = cloud_of(ctx)
    fences = [f for f in ctx.of("fence") if not _is_railing(f)]
    if not fences:
        raise Skip("no ground fences")
    findings: list[dict[str, Any]] = []
    total_m = gap_m = 0.0
    lines: list[tuple[Any, np.ndarray]] = []
    for fence in fences:
        axis = np.asarray(getattr(fence.params, "axis", None) or [], dtype=float)
        if axis.ndim != 2 or len(axis) < 2 or axis.shape[1] < 3:
            continue
        bottom = getattr(fence.params, "bottom_z", None)
        bottom = (
            np.asarray(bottom, float)
            if bottom is not None and len(bottom) == len(axis)
            else axis[:, 2] - float(fence.params.height or 1.0)
        )
        segment = np.linalg.norm(np.diff(axis[:, :2], axis=0), axis=1)
        distance = np.r_[0.0, np.cumsum(segment)]
        length = float(distance[-1])
        if length < 0.5:
            continue
        lines.append((fence, axis))
        stations = np.arange(FENCE_STEP_M / 2.0, length, FENCE_STEP_M)
        xs, ys = (
            np.interp(stations, distance, axis[:, 0]),
            np.interp(stations, distance, axis[:, 1]),
        )
        bottoms = np.interp(stations, distance, bottom)
        flagged = 0
        worst = 0.0
        measured = 0
        for x, y, b in zip(xs, ys, bottoms):
            ground = _ground_z(cloud, float(x), float(y))
            if ground is None:
                continue
            measured += 1
            gap = float(b - ground)
            if gap > FENCE_GAP_M:
                flagged += 1
                worst = max(worst, gap)
        if measured == 0:
            continue
        total_m += measured * FENCE_STEP_M
        gap_m += flagged * FENCE_STEP_M
        if flagged:
            findings.append(
                {
                    "ids": [fence.id],
                    "kind": "bottom_gap",
                    "gap_m": round(min(flagged * FENCE_STEP_M, length), 1),
                    "worst_m": round(worst, 2),
                    "text": f"{fence.id}: the bottom hangs up to {worst:.2f} m above the ground over {min(flagged * FENCE_STEP_M, length):.1f} m "
                    f"of {length:.1f} m",
                }
            )
    # gaps between two pieces of one fence line with fence points in between
    for i, (first, a) in enumerate(lines):
        for second, b in lines[i + 1 :]:
            for end_a, dir_a in (
                (a[0, :2], a[0, :2] - a[1, :2]),
                (a[-1, :2], a[-1, :2] - a[-2, :2]),
            ):
                for end_b, dir_b in (
                    (b[0, :2], b[0, :2] - b[1, :2]),
                    (b[-1, :2], b[-1, :2] - b[-2, :2]),
                ):
                    gap = float(np.linalg.norm(end_b - end_a))
                    if not 0.3 <= gap <= 3.0:
                        continue
                    da, db = (
                        dir_a / max(np.linalg.norm(dir_a), 1e-9),
                        dir_b / max(np.linalg.norm(dir_b), 1e-9),
                    )
                    across = (end_b - end_a) / gap
                    if float(da @ across) < 0.85 or float(db @ -across) < 0.85:
                        continue  # not on one line
                    corridor = LineString([tuple(end_a), tuple(end_b)])
                    x0, y0, x1, y1 = corridor.buffer(0.3).bounds
                    xyz, _classes = _points(cloud, x0, x1, y0, y1, (FENCE_CODE,))
                    if len(xyz) == 0:
                        continue
                    import shapely

                    inside = shapely.contains_xy(
                        corridor.buffer(0.3), xyz[:, 0], xyz[:, 1]
                    ).sum()
                    if inside >= 10:
                        gap_m += gap
                        findings.append(
                            {
                                "ids": [first.id, second.id],
                                "kind": "line_gap",
                                "gap_m": round(gap, 2),
                                "points": int(inside),
                                "text": f"{first.id} and {second.id}: {gap:.1f} m gap in the fence line where {int(inside)} fence points continue",
                            }
                        )
    if total_m <= 0:
        raise Skip("no fence station with ground points")
    score = max(0.0, 1.0 - 2.0 * gap_m / total_m)
    ids = sorted({element for f in findings for element in f["ids"]})
    details = (
        "every fence runs down to the ground without gaps"
        if not findings
        else "; ".join(f["text"] for f in findings[:6])
        + " -- lower the bottom edge to the ground / close the gap like the real fence"
    )
    return result(
        "outdoor.fence_continuity",
        score,
        not findings,
        details,
        ids,
        metrics={
            "fence_m": round(total_m, 1),
            "gap_m": round(gap_m, 1),
            "findings": findings[:20],
        },
    )


# ------------------------------------------------------------------------------------------- surface boundaries


def check_pavement_boundary_fit(ctx: Any) -> Check:
    """Each 0.5 m cell's majority ground class (road / sidewalk / path / terrain) against the kind of the modelled
    area there; disagreements more than 1 m from a modelled boundary that form patches >= 6 m2 are misfits.  Zig-zag
    boundaries (raster staircases) are named too."""
    import shapely
    from shapely.ops import unary_union

    from samcloud.assistant.quality.indoor_fit import _components, staircase_steps

    cloud = cloud_of(ctx)
    if not ctx.pavement_polygons and not ctx.terrain_polygons:
        raise Skip("the scene has no pavement or terrain")
    kinds: dict[str, list[tuple[str, Any]]] = {}
    for element in ctx.of("pavement"):
        polygon = ctx.pavement_polygons.get(element.id)
        if polygon is not None:
            kind = str(getattr(element.params, "kind", "road"))
            kinds.setdefault(
                "sidewalk" if kind in ("sidewalk", "trottoir") else kind, []
            ).append((element.id, polygon))
    for element_id, polygon in ctx.terrain_polygons.items():
        kinds.setdefault("terrain", []).append((element_id, polygon))
    names = ["road", "sidewalk", "path", "terrain"]
    codes = {
        "road": ROAD_CODES,
        "sidewalk": SIDEWALK_CODES,
        "path": PATH_CODES,
        "terrain": TERRAIN_CODES,
    }
    # terrain is what is left of the site: pavements are cut out of it
    pavements = (
        unary_union(
            [p for kind, rows in kinds.items() if kind != "terrain" for _id, p in rows]
        )
        if any(kind != "terrain" for kind in kinds)
        else None
    )
    unions = {}
    for kind in names:
        rows = kinds.get(kind) or []
        if not rows:
            continue
        union = unary_union([p for _id, p in rows])
        if kind == "terrain" and pavements is not None:
            union = union.difference(pavements)
        unions[kind] = union
    site = ctx.surface
    if site is None:
        raise Skip("no ground surface")
    x0, y0, x1, y1 = site.bounds
    origin = np.array([x0, y0])
    shape = (
        int(math.ceil((x1 - x0) / SURFACE_CELL_M)),
        int(math.ceil((y1 - y0) / SURFACE_CELL_M)),
    )
    if shape[0] * shape[1] > 6_000_000:
        raise Skip("site too large for the boundary check")
    xyz, classes = _points(
        cloud, x0, x1, y0, y1, ROAD_CODES + SIDEWALK_CODES + PATH_CODES + TERRAIN_CODES
    )
    ij = np.floor((xyz[:, :2] - origin) / SURFACE_CELL_M).astype(np.int64)
    ok = (
        (ij[:, 0] >= 0)
        & (ij[:, 1] >= 0)
        & (ij[:, 0] < shape[0])
        & (ij[:, 1] < shape[1])
    )
    ij, classes = ij[ok], classes[ok]
    votes = np.zeros((len(names),) + shape, dtype=np.int32)
    for k, kind in enumerate(names):
        mask = np.isin(classes, np.asarray(codes[kind], dtype=classes.dtype))
        np.add.at(votes[k], (ij[mask, 0], ij[mask, 1]), 1)
    total = votes.sum(axis=0)
    majority = votes.argmax(axis=0)
    share = votes.max(axis=0) / np.maximum(total, 1)
    measured = (total >= 4) & (share >= 0.7)
    ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    cx, cy = (
        origin[0] + (ii + 0.5) * SURFACE_CELL_M,
        origin[1] + (jj + 0.5) * SURFACE_CELL_M,
    )
    model = np.full(shape, -1, dtype=np.int64)
    for k, kind in enumerate(names):
        union = unions.get(kind)
        if union is None or union.is_empty:
            continue
        inner = union.buffer(-BOUNDARY_TOLERANCE_M)
        if inner.is_empty:
            continue
        model[shapely.contains_xy(inner, cx, cy)] = k
    compared = measured & (model >= 0)
    wrong = compared & (majority != model)
    findings: list[dict[str, Any]] = []
    misfit_area = 0.0
    if np.any(wrong):
        cells = np.argwhere(wrong)
        for component in _components(cells):
            area = len(component) * SURFACE_CELL_M**2
            if area < MIN_MISFIT_M2:
                continue
            misfit_area += area
            centre = origin + (component.mean(axis=0) + 0.5) * SURFACE_CELL_M
            modelled = names[
                int(np.bincount(model[component[:, 0], component[:, 1]]).argmax())
            ]
            seen = names[
                int(
                    np.bincount(
                        majority[component[:, 0], component[:, 1]], minlength=len(names)
                    ).argmax()
                )
            ]
            probe = shapely.Point(float(centre[0]), float(centre[1]))
            element_id = next(
                (
                    eid
                    for eid, polygon in kinds.get(modelled, [])
                    if polygon.contains(probe)
                ),
                None,
            )
            findings.append(
                {
                    "ids": [element_id or f"surface-{modelled}"],
                    "kind": "class",
                    "modelled": modelled,
                    "points": seen,
                    "area_m2": round(area, 1),
                    "xy": [round(float(centre[0]), 1), round(float(centre[1]), 1)],
                    "text": f"{area:.0f} m2 modelled as {modelled}{' ' + element_id if element_id else ''} but the points say {seen} "
                    f"(e={centre[0] + ctx.origin[0]:.1f} n={centre[1] + ctx.origin[1]:.1f})",
                }
            )
    zigzag = []
    for kind, rows in kinds.items():
        if kind == "terrain":
            continue
        for element_id, polygon in rows:
            for part in getattr(polygon, "geoms", [polygon]):
                if part.geom_type != "Polygon":
                    continue
                steps = staircase_steps(np.asarray(part.exterior.coords), 0.6)
                if steps >= 4:
                    zigzag.append(element_id)
                    findings.append(
                        {
                            "ids": [element_id],
                            "kind": "zigzag",
                            "steps": steps,
                            "text": f"{element_id} ({kind}): boundary has {steps} raster steps (draw a smooth line)",
                        }
                    )
                    break
    compared_area = float(compared.sum()) * SURFACE_CELL_M**2
    if compared_area <= 0:
        raise Skip("no classified ground cells inside the modelled areas")
    pavement_count = sum(len(rows) for kind, rows in kinds.items() if kind != "terrain")
    score = max(
        0.0,
        1.0
        - 4.0 * misfit_area / compared_area
        - 0.5 * len(zigzag) / max(pavement_count, 1),
    )
    findings.sort(key=lambda f: -(f.get("area_m2") or 0.0))
    ids = sorted({f["ids"][0] for f in findings})
    details = (
        "road / sidewalk / path / terrain areas follow their classes"
        if not findings
        else "; ".join(f["text"] for f in findings[:6])
        + " -- move the boundary to where the classes change (check with photos)"
    )
    return result(
        "outdoor.pavement_boundary_fit",
        score,
        not findings,
        details,
        ids,
        metrics={
            "compared_m2": round(compared_area, 1),
            "misfit_m2": round(misfit_area, 1),
            "zigzag": len(zigzag),
            "agreement": round(float(1.0 - wrong.sum() / max(compared.sum(), 1)), 3),
            "findings": findings[:20],
        },
    )


# ------------------------------------------------------------------------------------------------ hole structures


def hole_structures(ctx: Any, holes: list[Any]) -> list[dict[str, Any] | None]:
    """For each hole polygon: None, or the evidence of an unmodelled structure inside it (>= 30 unclassified /
    building / structure points more than 1.5 m above the ground around the hole)."""
    import shapely

    cloud = getattr(ctx, "cloud", None)
    if cloud is None:
        return [None for _hole in holes]
    rows: list[dict[str, Any] | None] = []
    for hole in holes:
        x0, y0, x1, y1 = hole.buffer(2.0).bounds
        xyz, classes = _points(cloud, x0, x1, y0, y1)
        if len(xyz) == 0:
            rows.append(None)
            continue
        ring = hole.buffer(2.0).difference(hole)
        in_ring = shapely.contains_xy(ring, xyz[:, 0], xyz[:, 1])
        ground_mask = (
            np.isin(classes, np.asarray(GROUND_CODES, dtype=classes.dtype)) & in_ring
        )
        if ground_mask.sum() >= 5:
            ground = float(np.median(xyz[ground_mask, 2]))
        elif (
            in_ring.sum() >= 20
        ):  # the hole is surrounded by other objects: the lowest points around it are the ground
            ground = float(np.percentile(xyz[in_ring, 2], 5))
        else:
            rows.append(None)
            continue
        inside = shapely.contains_xy(hole, xyz[:, 0], xyz[:, 1])
        high = (
            inside
            & (xyz[:, 2] > ground + 1.5)
            & np.isin(classes, np.asarray(STRUCTURE_CODES, dtype=classes.dtype))
        )
        if high.sum() < 30:
            rows.append(None)
            continue
        codes, counts = np.unique(classes[high], return_counts=True)
        rows.append(
            {
                "points": int(high.sum()),
                "height_m": round(float(np.percentile(xyz[high, 2], 95) - ground), 1),
                "classes": {int(c): int(n) for c, n in zip(codes, counts)},
            }
        )
    return rows


__all__ = [
    "check_building_closed_bottom",
    "check_facade_windows",
    "check_fence_continuity",
    "check_pavement_boundary_fit",
    "check_roof_fit",
    "hole_structures",
]
