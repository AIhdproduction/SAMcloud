# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor quality checks on the site Scene of a drone project and its exports.

Read-only and generic.  Coordinates are the Scene's local metres (``LV95 - settings.origin_offset``); the DXF is in
LV95 and is shifted by the same offset.  Vehicle footprints come from the instance list of the classified cloud
(``products/classified/instances.json``, COLMAP ENU), transformed with the project georeference -- only a handful of
points, so no point cloud is loaded.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.assistant.quality.common import Skip, id_list, mtime, polygon_of, ratio_score, result, turn_deg
from samcloud.assistant.quality.model import Check

DEFAULT_MOVABLE_CLASSES = ("vehicle", "construction machinery")
LABEL_IGNORE_LAYER_PREFIXES = ("S-TOPO", "X-NOTE", "0")
STAIR_SEGMENT_M = 0.6
FEATURE_ANGLE_DEG = 20.0
# roof staircase calibration (2026-11-29): straightened roofs (W2 pass 1/2 shadows of two sites) reach at most 2.6 % raster
# steps (a single real facade jog); the old boxy roofs 8-27 %.  Up to STAIR_GRACE the roof counts as straight, at
# STAIR_ZERO the score is 0; a building is flagged above STAIR_FLAG with at least STAIR_MIN_M metres of steps.
STAIR_GRACE = 0.03
STAIR_ZERO = 0.20
STAIR_FLAG = 0.05
STAIR_MIN_M = 2.0


def _kind(element: Any) -> str:
    kind = getattr(element, "kind", "")
    return str(getattr(kind, "value", kind))


def _mesh(element: Any) -> tuple[np.ndarray, np.ndarray] | None:
    params = getattr(element, "params", None)
    vertices = getattr(params, "vertices", None)
    triangles = getattr(params, "triangles", None)
    if not vertices or not triangles:
        return None
    try:
        return np.asarray(vertices, dtype=float).reshape(-1, 3), np.asarray(triangles, dtype=int).reshape(-1, 3)
    except (TypeError, ValueError):
        return None


FOOTPRINT_CLOSE_M = 0.05  # hairline gaps between the ground faces of one building are closed (one footprint for every check)


def _triangles_union(vertices: np.ndarray, triangles: np.ndarray) -> Any:
    """2D union of the projected triangles (degenerate ones dropped)."""
    import shapely
    from shapely.validation import make_valid

    if len(triangles) == 0:
        return None
    if len(vertices) == 0 or triangles.max(initial=-1) >= len(vertices) or triangles.min(initial=0) < 0:
        return None
    corners = vertices[triangles][:, :, :2]
    finite = np.all(np.isfinite(corners), axis=(1, 2))
    corners = corners[finite]
    if len(corners) == 0:
        return None
    area = 0.5 * np.abs((corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
                        - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1]))
    corners = corners[area > 1e-6]
    if len(corners) == 0:
        return None
    rings = np.concatenate([corners, corners[:, :1]], axis=1)
    polygons = shapely.polygons(rings)
    union = shapely.union_all(polygons, grid_size=1e-4)
    return union if union.is_valid else make_valid(union)


def _polygons(geometry: Any) -> list[Any]:
    from shapely.geometry import Polygon

    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    return [part for item in getattr(geometry, "geoms", []) for part in _polygons(item)]


def _line(points: Any) -> Any:
    from shapely.geometry import LineString

    try:
        array = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim != 2 or len(array) < 2 or not np.all(np.isfinite(array[:, :2])):
        return None
    line = LineString(array[:, :2])
    return line if line.length > 0 else None


@dataclass
class OutdoorContext:
    scene: Any
    project: Path | None = None
    scope: str = "site"
    scene_file: Path | None = None
    notes: list[str] = field(default_factory=list)
    photos: bool | None = None  # photo realism: None = use what is measured, True = measure, False = never

    @cached_property
    def origin(self) -> np.ndarray:
        try:
            return np.asarray(self.scene.settings.origin_offset, dtype=float)[:3]
        except (AttributeError, TypeError, ValueError):
            return np.zeros(3)

    @cached_property
    def by_kind(self) -> dict[str, list[Any]]:
        groups: dict[str, list[Any]] = {}
        for element in self.scene.elements.values():
            groups.setdefault(_kind(element), []).append(element)
        return groups

    def of(self, kind: str) -> list[Any]:
        return self.by_kind.get(kind, [])

    @cached_property
    def building_footprints(self) -> dict[str, Any]:
        footprints: dict[str, Any] = {}
        for building in self.of("building"):
            mesh = _mesh(building)
            if mesh is None:
                continue
            vertices, triangles = mesh
            roles = np.asarray(getattr(building.params, "face_roles", None) or [1] * len(triangles))
            chosen = triangles[roles == 0] if np.any(roles == 0) else triangles[roles == 2] if np.any(roles == 2) else triangles
            union = _triangles_union(vertices, chosen)
            if union is not None and not union.is_empty:
                # The ground faces of a merged building (two instances of one roof) leave hairline gaps; unclosed, the
                # roof / parapet / facade checks judged only the largest piece (321 of 1267 m2), the terrain check all
                closed = union.buffer(FOOTPRINT_CLOSE_M, join_style=2).buffer(-FOOTPRINT_CLOSE_M, join_style=2)
                footprints[building.id] = closed if not closed.is_empty and closed.area >= 0.9 * union.area else union
        return footprints

    @cached_property
    def building_union(self) -> Any:
        from shapely.ops import unary_union

        return unary_union(list(self.building_footprints.values())) if self.building_footprints else None

    @cached_property
    def pavement_polygons(self) -> dict[str, Any]:
        result_: dict[str, Any] = {}
        for pavement in self.of("pavement"):
            mesh = _mesh(pavement)
            if mesh is None:
                continue
            union = _triangles_union(*mesh)
            if union is not None and not union.is_empty:
                result_[pavement.id] = union
        return result_

    @cached_property
    def pavement_union(self) -> Any:
        """A hole in one mesh may already be filled by a neighbouring pavement."""
        from shapely.ops import unary_union

        return unary_union(list(self.pavement_polygons.values()))

    @cached_property
    def terrain_polygons(self) -> dict[str, Any]:
        result_: dict[str, Any] = {}
        for terrain in self.of("terrain"):
            mesh = _mesh(terrain)
            if mesh is None:
                continue
            union = _triangles_union(*mesh)
            if union is not None and not union.is_empty:
                result_[terrain.id] = union
        return result_

    @cached_property
    def surface(self) -> Any:
        import shapely

        parts = list(self.pavement_polygons.values()) + list(self.terrain_polygons.values())
        if not parts:
            return None
        return shapely.union_all(parts, grid_size=1e-4)

    @cached_property
    def site_hull(self) -> Any:
        """The ground surface with every hole filled (the processed site area)."""
        from shapely.geometry import Polygon
        from shapely.ops import unary_union

        if self.surface is None:
            return None
        return unary_union([Polygon(part.exterior) for part in _polygons(self.surface)])

    @cached_property
    def cloud(self) -> Any:
        """The classified working cloud of the site (samcloud.assistant.domains.outdoor_cloud.OutdoorCloud, cached per
        project) or None: the point-cloud checks are skipped then."""
        if self.project is None:
            return None
        try:
            from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud

            return OutdoorCloud.load(self.project)
        except Exception as error:  # noqa: BLE001 - no cloud: the cloud checks are skipped, the reason is noted
            self.notes.append(f"no classified working cloud ({type(error).__name__}): the point-cloud checks are skipped")
            return None

    def surface_label_at(self, geometry: Any) -> tuple[str | None, str | None]:
        """(surface label, element id) covering most of ``geometry``: road / sidewalk / path / terrain."""
        best: tuple[float, str | None, str | None] = (0.0, None, None)
        for element in self.of("pavement"):
            polygon = self.pavement_polygons.get(element.id)
            if polygon is None or not polygon.intersects(geometry):
                continue
            area = float(polygon.intersection(geometry).area)
            if area > best[0]:
                best = (area, str(getattr(element.params, "kind", "road")), element.id)
        for element_id, polygon in self.terrain_polygons.items():
            if polygon.intersects(geometry):
                area = float(polygon.intersection(geometry).area)
                if area > best[0]:
                    best = (area, "terrain", element_id)
        return best[1], best[2]


# ----------------------------------------------------------------------------------------------------- vehicles

def _movable_classes(project: Path | None) -> tuple[str, ...]:
    """Movable object classes: ``config/drone_outdoor.yaml`` (``*.movable_classes`` when present) or the default."""
    try:
        import yaml

        root = Path(__file__).resolve().parents[3] / "config" / "drone_outdoor.yaml"
        data = yaml.safe_load(root.read_text(encoding="utf-8")) or {}
        for section in ("terrain", "pavement", "environment", "surface_fill", "movable"):
            value = (data.get(section) or {}).get("movable_classes") if isinstance(data.get(section), dict) else None
            if isinstance(value, list) and value:
                return tuple(str(item).strip().lower() for item in value)
    except Exception:  # noqa: BLE001 - defaults below
        pass
    return DEFAULT_MOVABLE_CLASSES


def vehicle_footprints(ctx: OutdoorContext) -> list[tuple[str, Any]]:
    """(name, local footprint polygon) of every movable instance of the classified cloud."""
    if ctx.project is None:
        raise Skip("no project directory")
    path = ctx.project / "products" / "classified" / "instances.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Skip("no instance list of the classified cloud") from None
    items = data.get("instances") if isinstance(data, dict) else data
    classes = _movable_classes(ctx.project)
    movable = [item for item in items or [] if isinstance(item, dict) and str(item.get("class_name", "")).lower() in classes
               and item.get("bbox_min") and item.get("bbox_max")]
    if not movable:
        raise Skip("no vehicles or other movable objects in the classified cloud")
    from samcloud.pointcloud.georeference import enu_to_target, load_georeference
    from shapely.geometry import MultiPoint

    georeference_path = ctx.project / "products" / "georeference.json"
    corners = []
    for item in movable:
        lo, hi = np.asarray(item["bbox_min"], float), np.asarray(item["bbox_max"], float)
        corners.append([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]]])
    if getattr(ctx.scene.settings.crs, "name", None) == "LOCAL":
        local = np.asarray(corners)[:, :, :2] / ctx.scene.derived["samcloud_frame"]["UnitsPerMetre"]
    else:
        if not georeference_path.is_file():
            raise Skip("no georeference: vehicle positions cannot be placed")
        lv95 = enu_to_target(np.asarray(corners, float).reshape(-1, 3), load_georeference(georeference_path), "EPSG:2056")
        local = lv95.reshape(-1, 4, 3)[:, :, :2] - ctx.origin[:2]
    footprints = []
    for item, quad in zip(movable, local):
        hull = MultiPoint([tuple(p) for p in quad]).convex_hull
        if hull.area <= 0.5:
            continue
        shrunk = hull.buffer(-0.15, join_style=2)
        footprints.append((f"{item.get('class_name')}-{item.get('id')}", shrunk if shrunk.area > 0.3 else hull))
    return footprints


def check_surface_under_vehicles(ctx: OutdoorContext) -> Check:
    """Under every vehicle the ground continues: covered by terrain / pavement (>= 95 %), not inside a hole of a
    pavement (the car's outline cut out of the road), and -- when the car stands in one pavement kind -- filled with
    that kind (a car on the sidewalk is not a terrain island in it)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    if ctx.surface is None:
        raise Skip("the scene has no terrain or pavement")
    vehicles = vehicle_footprints(ctx)
    hull = ctx.site_hull
    buildings = ctx.building_union
    kinds: dict[str, list[Any]] = {}
    for element in ctx.of("pavement"):
        polygon = ctx.pavement_polygons.get(element.id)
        if polygon is not None:
            kinds.setdefault(str(getattr(element.params, "kind", "road")), []).append(polygon)
    kind_union = {kind: unary_union(parts) for kind, parts in kinds.items()}
    bad: list[str] = []
    ids: list[str] = []
    texts: list[str] = []
    coverages: list[float] = []
    reasons = {"gap": 0, "pavement_hole": 0, "wrong_fill": 0}
    for name, footprint in vehicles:
        centre = footprint.centroid
        if hull is None or not hull.buffer(-0.5).contains(centre):
            continue  # outside the processed site
        if buildings is not None and buildings.contains(centre):
            continue  # under a roof (garage, car port): no ground surface expected
        area = float(footprint.area)
        coverage = float(footprint.intersection(ctx.surface).area / area)
        coverages.append(coverage)
        problem = None
        element_id = None
        if coverage < 0.95:
            around, element_id = ctx.surface_label_at(footprint.buffer(1.0).difference(footprint))
            problem = ("gap", f"{name}: only {coverage * 100:.0f} % of its footprint has ground surface"
                       + (f" (surroundings: {around} {element_id})" if around else ""))
        if problem is None:
            for element in ctx.of("pavement"):
                polygon = ctx.pavement_polygons.get(element.id)
                if polygon is None or not polygon.buffer(1.0).intersects(footprint):
                    continue
                filled = unary_union([Polygon(part.exterior) for part in _polygons(polygon)])
                hole = float(footprint.intersection(filled).difference(ctx.pavement_union).area / area)
                if hole > 0.3:
                    kind = str(getattr(element.params, "kind", "road"))
                    element_id = element.id
                    problem = ("pavement_hole", f"{name}: stands in a hole of {kind} {element.id} ({hole * 100:.0f} % of its "
                                                f"footprint): the {kind} must continue under it")
                    break
        if problem is None and kind_union:
            ring = footprint.buffer(1.0).difference(footprint)
            shares = {kind: float(ring.intersection(union).area / max(ring.area, 1e-9)) for kind, union in kind_union.items()}
            kind, share = max(shares.items(), key=lambda item: item[1])
            if share >= 0.75:
                inside = float(footprint.intersection(kind_union[kind]).area / area)
                if inside < 0.7:
                    _label, element_id = ctx.surface_label_at(ring)
                    problem = ("wrong_fill", f"{name}: surrounded by {kind} but only {inside * 100:.0f} % {kind} under it")
        if problem is not None:
            reasons[problem[0]] += 1
            bad.append(name)
            texts.append(problem[1])
            if element_id:
                ids.append(element_id)
    if not coverages:
        raise Skip("no vehicle inside the processed site")
    details = (f"the surface continues under all {len(coverages)} vehicles" if not bad else
               f"{len(bad)} of {len(coverages)} vehicles interrupt the ground surface: " + "; ".join(texts[:6]))
    return result("outdoor.surface_under_vehicles", ratio_score(len(bad), len(coverages)), not bad, details, ids,
                  metrics={"vehicles": len(coverages), "bad": len(bad), **reasons,
                           "mean_coverage": round(float(np.mean(coverages)), 3), "min_coverage": round(float(np.min(coverages)), 3)})


def check_surface_no_holes(ctx: OutdoorContext) -> Check:
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union

    if ctx.surface is None:
        raise Skip("the scene has no terrain or pavement")
    allowed = []
    if ctx.building_union is not None:
        allowed.append(ctx.building_union.buffer(0.5))
    for wall in ctx.of("site_wall"):
        footprint = getattr(wall.params, "footprint", None)
        polygon = polygon_of(footprint) if footprint else None
        if polygon is None:
            line = _line(getattr(wall.params, "axis", None))
            if line is not None:
                polygon = line.buffer(float(getattr(wall.params, "thickness", 0.3) or 0.3) / 2 + 0.2)
        if polygon is not None:
            allowed.append(polygon.buffer(0.2))
    for manhole in ctx.of("manhole"):
        centre = getattr(manhole.params, "center", None)
        if centre:
            allowed.append(Point(centre[0], centre[1]).buffer(float(manhole.params.diameter or 0.7) / 2 + 0.2))
    for tree in ctx.of("tree"):
        xy = getattr(tree.params, "trunk_xy", None)
        if xy:
            allowed.append(Point(xy[0], xy[1]).buffer(max(float(tree.params.trunk_diameter or 0.3), 0.3)))
    allowed_union = unary_union(allowed) if allowed else None
    holes = []
    total_area = 0.0
    for part in _polygons(ctx.surface):
        total_area += part.area
        for ring in part.interiors:
            hole = Polygon(ring)
            remainder = hole if allowed_union is None else hole.difference(allowed_union)
            area = float(remainder.area)
            if area >= 1.0:
                holes.append((area, hole))
    holes.sort(key=lambda item: -item[0])
    # v2: a hole with high unclassified / building / structure points is probably an unmodelled structure: a hint for
    # the agent (model it), no penalty (filling it with ground would be wrong)
    structures: list[dict[str, Any]] = []
    try:
        from samcloud.assistant.quality.outdoor_fit import hole_structures

        evidence = hole_structures(ctx, [hole for _area, hole in holes])
    except Exception:  # noqa: BLE001 - no evidence: every hole counts
        evidence = [None for _hole in holes]
    kept = []
    for (area, hole), found in zip(holes, evidence):
        if found is None:
            kept.append((area, hole))
            continue
        centre = hole.representative_point()
        structures.append({"area_m2": round(area, 1), "e": round(centre.x + ctx.origin[0], 1), "n": round(centre.y + ctx.origin[1], 1), **found})
    holes = kept
    hole_area = sum(area for area, _hole in holes)
    fraction = hole_area / max(total_area, 1e-9)
    ids: list[str] = []
    texts: list[str] = []
    for area, hole in holes[:6]:
        label, element_id = ctx.surface_label_at(hole.buffer(0.5).difference(hole))
        centre = hole.representative_point()
        texts.append(f"{area:.1f} m2 at e={centre.x + ctx.origin[0]:.1f} n={centre.y + ctx.origin[1]:.1f}" + (f" in {label} {element_id}" if label else ""))
        if element_id:
            ids.append(element_id)
    score = max(0.0, 1.0 - 0.08 * len(holes) - 10.0 * fraction)
    details = "the ground surface is closed (only building footprints are open)" if not holes else (
        f"{len(holes)} hole(s) in the ground surface ({hole_area:.1f} m2): " + "; ".join(texts))
    if structures:
        details += "; hint: " + "; ".join(
            f"{s['area_m2']:.0f} m2 hole at e={s['e']:.1f} n={s['n']:.1f} holds {s['points']} points up to {s['height_m']:.1f} m high"
            for s in structures[:4]) + " -- probably an unmodelled structure: model it (building / structure), do not fill it with ground"
    # a hint stays visible in the failing list (it is listed last: tiny weight), but costs almost nothing
    score = max(0.0, score - min(0.05, 0.01 * len(structures)))
    return result("outdoor.surface_no_holes", score, not holes and not structures, details, ids,
                  metrics={"holes": len(holes), "hole_area_m2": round(hole_area, 2), "surface_area_m2": round(total_area, 1),
                           "structures": structures[:10]})


# --------------------------------------------------------------------------------------------------------- labels

def _dxf_labels(path: Path, origin: np.ndarray) -> list[tuple[str, str, np.ndarray]]:
    """(layer, text, local xy) of every TEXT / MTEXT and attributed INSERT outside the ignored layers (streamed)."""
    from ezdxf.addons import iterdxf

    rows: list[tuple[str, str, np.ndarray]] = []
    document = iterdxf.opendxf(str(path))
    try:
        for entity in document.modelspace(types=["TEXT", "MTEXT", "INSERT"]):
            kind = entity.dxftype()
            layer = str(entity.dxf.get("layer", "0"))
            if layer.upper().startswith(LABEL_IGNORE_LAYER_PREFIXES[:2]) or layer == "0" and kind != "INSERT":
                continue
            try:
                point = np.asarray(entity.dxf.insert, float)[:2] - origin[:2]
                if kind == "TEXT":
                    text = str(entity.dxf.text)
                elif kind == "MTEXT":
                    text = str(entity.plain_text()) if hasattr(entity, "plain_text") else str(entity.text)
                else:
                    attribs = list(getattr(entity, "attribs", []) or [])
                    if not attribs:
                        continue
                    text = " ".join(str(a.dxf.text) for a in attribs if str(a.dxf.text))
                if text.strip():
                    rows.append((layer, text, point))
            except Exception:  # noqa: BLE001 - one odd entity does not stop the check
                continue
    finally:
        document.close()
    return rows


_LABEL_REACH = {"building": 3.0, "tree": 1.5, "shrub": 1.5, "manhole": 1.0, "fence": 1.5, "site_wall": 1.5, "pavement": 0.5, "curb": 1.0}
_LABEL_NAMES = {"building": "buildings", "tree": "trees", "shrub": "shrubs", "manhole": "manholes", "fence": "fences",
                "site_wall": "site walls", "pavement": "pavement areas", "curb": "curbs (measured height)"}


_LABEL_LAYER_HINTS = {
    "building": ("BLDG", "GEB", "BUILD", "HAUS"), "tree": ("TREE", "BAUM"), "shrub": ("SHRUB", "STRAUCH", "BUSCH"),
    "manhole": ("MANH", "SCHACHT"), "fence": ("FENC", "ZAUN", "RAIL", "GELAEND"), "site_wall": ("WALL", "MAUER"),
    "pavement": ("PAVE", "WALK", "ROAD", "STRA", "BELAG", "PATH", "WEG", "TROTT"), "curb": ("CURB", "RAND"),
}
_LABEL_WORDS = {
    "building": ("gebäude", "building", "haus", "geb."), "tree": ("baum", "tree"), "shrub": ("strauch", "shrub", "busch"),
    "manhole": ("schacht", "manhole", "deckel"), "fence": ("zaun", "fence", "geländer", "railing"),
    "site_wall": ("mauer", "wall"), "pavement": ("strasse", "straße", "road", "trottoir", "gehweg", "sidewalk", "weg", "path", "platz", "belag"),
    "curb": ("randstein", "curb", "bordstein"),
}


def _label_matches(kind: str, layer: str, text: str) -> bool:
    """A label of ``kind``: on a layer whose name hints at the kind, or a text naming it (de / en)."""
    upper = str(layer).upper()
    if any(hint in upper for hint in _LABEL_LAYER_HINTS.get(kind, ())):
        return True
    lowered = str(text).casefold()
    return any(word in lowered for word in _LABEL_WORDS.get(kind, ()))


def _label_geometry(ctx: OutdoorContext, element: Any) -> Any:
    from shapely.geometry import Point

    kind = _kind(element)
    params = element.params
    if kind == "building":
        return ctx.building_footprints.get(element.id)
    if kind in ("tree", "shrub"):
        xy = getattr(params, "trunk_xy", None) or getattr(params, "center", None)
        return None if not xy else Point(xy[0], xy[1])
    if kind == "manhole":
        centre = getattr(params, "center", None)
        return None if not centre else Point(centre[0], centre[1])
    if kind in ("fence", "curb"):
        return _line(getattr(params, "axis", None))
    if kind == "site_wall":
        return _line(getattr(params, "axis", None)) or polygon_of(getattr(params, "footprint", None) or [])
    if kind == "pavement":
        polygon = ctx.pavement_polygons.get(element.id)
        return None if polygon is None or polygon.area < 5.0 else polygon
    return None


def check_labels(ctx: OutdoorContext) -> Check:
    if ctx.project is None:
        raise Skip("no project directory")
    path = ctx.project / "products" / "environment" / "outdoor.dxf"
    if not path.is_file():
        raise Skip("no outdoor DXF export yet")
    if ctx.scene_file is not None and (mtime(path) or 0.0) < (mtime(ctx.scene_file) or 0.0) - 1.0:
        ctx.notes.append("the outdoor DXF is older than the scene: the label check reads the last export")
    rows = _dxf_labels(path, ctx.origin)
    from shapely.geometry import Point
    from shapely.strtree import STRtree

    points = [Point(*row[2]) for row in rows]
    tree = STRtree(points) if points else None
    counts: dict[str, list[int]] = {}
    missing: list[str] = []
    for kind in ("building", "tree", "shrub", "manhole", "fence", "site_wall", "pavement", "curb"):
        for element in ctx.of(kind):
            if kind == "curb" and str((element.param_origin or {}).get("height", "")) != "measured":
                continue
            geometry = _label_geometry(ctx, element)
            if geometry is None:
                continue
            entry = counts.setdefault(kind, [0, 0])
            entry[0] += 1
            found = False
            if tree is not None:
                inside = geometry.buffer(0.5) if kind in ("building", "pavement") else None
                for index in tree.query(geometry.buffer(_LABEL_REACH[kind])):
                    layer, text, _point = rows[int(index)]
                    own = _label_matches(kind, layer, text)
                    foreign = not own and any(_label_matches(other, layer, text) for other in _LABEL_LAYER_HINTS if other != kind)
                    if own or (inside is not None and not foreign and inside.contains(points[int(index)])):
                        found = True
                        break
            if found:
                entry[1] += 1
            else:
                missing.append(element.id)
    total = sum(n for n, _hit in counts.values())
    if total == 0:
        raise Skip("no object that needs a label")
    labelled = sum(hit for _n, hit in counts.values())
    parts = ", ".join(f"{_LABEL_NAMES[k]} {hit}/{n}" for k, (n, hit) in counts.items())
    details = f"labelled: {parts}" if not missing else f"unlabelled objects in the DXF ({parts}); e.g. {id_list(missing, 6)}"
    return result("outdoor.labels", labelled / total, not missing, details, missing,
                  metrics={k: {"total": n, "labelled": hit} for k, (n, hit) in counts.items()})


# ---------------------------------------------------------------------------------------------------------- roofs

def roof_staircase(vertices: np.ndarray, triangles: np.ndarray, roles: np.ndarray,
                   steps_out: list[tuple[tuple[float, float], tuple[float, float]]] | None = None) -> dict[str, float]:
    """Feature edges of the roof (boundary, roof-wall, roof-roof with > 20 degrees) chained into polylines; the share
    of their length in staircase steps (segments < 0.6 m between two ~90 degree turns of opposite sign).

    ``steps_out`` (optional) receives the plan segments ``((x0, y0), (x1, y1))`` counted as raster steps."""
    if len(triangles) == 0 or not np.any(roles == 2):
        return {"feature_m": 0.0, "stair_m": 0.0, "fraction": 0.0, "vertices_per_m": 0.0, "chains": 0}
    key = np.round(vertices / 0.002).astype(np.int64)
    _unique, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    welded = np.zeros((inverse.max() + 1, 3))
    welded[inverse] = vertices
    faces = inverse[triangles]
    normals = np.cross(welded[faces[:, 1]] - welded[faces[:, 0]], welded[faces[:, 2]] - welded[faces[:, 0]])
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 1e-9
    normals[valid] /= norms[valid][:, None]
    edges: dict[tuple[int, int], list[int]] = {}
    for index, face in enumerate(faces):
        if not valid[index]:
            continue
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = int(face[i]), int(face[j])
            if a == b:
                continue
            edges.setdefault((a, b) if a < b else (b, a), []).append(index)
    cos_limit = math.cos(math.radians(FEATURE_ANGLE_DEG))
    feature: list[tuple[int, int]] = []
    for edge, faces_of in edges.items():
        roof = [f for f in faces_of if roles[f] == 2]
        if not roof:
            continue
        if len(faces_of) == 1:
            feature.append(edge)
            continue
        if any(roles[f] != 2 for f in faces_of):
            feature.append(edge)
            continue
        first, second = faces_of[0], faces_of[1]
        if float(abs(normals[first] @ normals[second])) < cos_limit:
            feature.append(edge)
    if not feature:
        return {"feature_m": 0.0, "stair_m": 0.0, "fraction": 0.0, "vertices_per_m": 0.0, "chains": 0}
    xy = welded[:, :2]
    # 2D graph (vertices that coincide in plan are merged so a vertical step wall does not split a chain)
    plan_key = np.round(xy / 0.01).astype(np.int64)
    _u, plan_index = np.unique(plan_key, axis=0, return_inverse=True)
    plan_index = plan_index.reshape(-1)
    plan_xy = np.zeros((plan_index.max() + 1, 2))
    plan_xy[plan_index] = xy
    adjacency: dict[int, set[int]] = {}
    for a, b in feature:
        pa, pb = int(plan_index[a]), int(plan_index[b])
        if pa == pb:
            continue
        adjacency.setdefault(pa, set()).add(pb)
        adjacency.setdefault(pb, set()).add(pa)
    visited: set[tuple[int, int]] = set()
    chains: list[list[int]] = []
    for start in adjacency:
        if len(adjacency[start]) == 2:
            continue
        for following in adjacency[start]:
            if (start, following) in visited:
                continue
            chain = [start, following]
            visited.update({(start, following), (following, start)})
            while len(adjacency[chain[-1]]) == 2:
                nxt = next((n for n in adjacency[chain[-1]] if n != chain[-2]), None)
                if nxt is None or (chain[-1], nxt) in visited:
                    break
                visited.update({(chain[-1], nxt), (nxt, chain[-1])})
                chain.append(nxt)
            chains.append(chain)
    for start in adjacency:  # closed loops of degree-2 vertices
        for following in adjacency[start]:
            if (start, following) in visited:
                continue
            chain = [start, following]
            visited.update({(start, following), (following, start)})
            while True:
                nxt = next((n for n in adjacency[chain[-1]] if n != chain[-2] and (chain[-1], n) not in visited), None)
                if nxt is None:
                    break
                visited.update({(chain[-1], nxt), (nxt, chain[-1])})
                chain.append(nxt)
            chains.append(chain)
    feature_m = stair_m = 0.0
    vertex_count = 0
    for chain in chains:
        points = plan_xy[chain]
        closed = len(chain) > 3 and chain[0] == chain[-1]
        segments = np.diff(points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        keep = lengths > 1e-6
        segments, lengths = segments[keep], lengths[keep]
        starts = points[:-1][keep]
        if len(segments) == 0:
            continue
        feature_m += float(lengths.sum())
        vertex_count += len(segments) + (0 if closed else 1)
        count = len(segments)
        turns = [turn_deg(segments[i - 1], segments[i]) if (i > 0 or closed) else 0.0 for i in range(count)]
        riser = np.zeros(count, dtype=bool)
        for i in range(count):
            if lengths[i] >= STAIR_SEGMENT_M:
                continue
            if not closed and (i == 0 or i == count - 1):
                continue
            before = turns[i]
            after = turns[(i + 1) % count] if (i + 1 < count or closed) else 0.0
            if 60.0 <= abs(before) <= 120.0 and 60.0 <= abs(after) <= 120.0 and before * after < 0:
                riser[i] = True
        # a raster staircase repeats: a riser counts when the next-but-one segment is a riser too (a single facade jog
        # does not); it and both treads next to it (capped at 1.5 m each) are raster steps
        stair_length = np.zeros(count)
        for i in np.flatnonzero(riser):
            neighbours = [(i - 2) % count, (i + 2) % count] if closed else [j for j in (i - 2, i + 2) if 0 <= j < count]
            if not any(riser[j] for j in neighbours):
                continue
            stair_length[i] = lengths[i]
            for j in ((i - 1) % count, (i + 1) % count):
                stair_length[j] = max(stair_length[j], min(float(lengths[j]), 1.5))
        if steps_out is not None:
            for i in np.flatnonzero(stair_length > 0):
                end = starts[i] + segments[i]
                steps_out.append(((float(starts[i][0]), float(starts[i][1])), (float(end[0]), float(end[1]))))
        stair_m += float(stair_length.sum())
    fraction = stair_m / feature_m if feature_m > 0 else 0.0
    return {"feature_m": round(feature_m, 2), "stair_m": round(stair_m, 2), "fraction": round(fraction, 4),
            "vertices_per_m": round(vertex_count / feature_m, 3) if feature_m > 0 else 0.0, "chains": len(chains)}


def stair_score(fraction: float) -> float:
    """Score of one roof from its staircase fraction: 1 up to STAIR_GRACE, linear to 0 at STAIR_ZERO."""
    return max(0.0, min(1.0, 1.0 - (float(fraction) - STAIR_GRACE) / (STAIR_ZERO - STAIR_GRACE)))


def check_roof_edges_straight(ctx: OutdoorContext) -> Check:
    buildings = ctx.of("building")
    if not buildings:
        raise Skip("the scene has no buildings")
    values: list[float] = []
    lengths: list[float] = []  # the score is weighted by roof edge length: a boxy main building counts most
    bad: list[str] = []
    texts: list[str] = []
    stats: dict[str, Any] = {}
    for building in buildings:
        mesh = _mesh(building)
        if mesh is None:
            continue
        vertices, triangles = mesh
        roles = np.asarray(getattr(building.params, "face_roles", None) or [1] * len(triangles))
        if len(roles) != len(triangles):
            roles = np.ones(len(triangles), int)
        steps: list[tuple[tuple[float, float], tuple[float, float]]] = []
        info = roof_staircase(vertices, triangles, roles, steps_out=steps)
        stats[building.id] = info
        if info["feature_m"] <= 0:
            continue
        values.append(stair_score(info["fraction"]))
        lengths.append(float(info["feature_m"]))
        if info["fraction"] > STAIR_FLAG and info["stair_m"] >= STAIR_MIN_M:
            bad.append(building.id)
            where = ""
            if steps:
                longest = max(steps, key=lambda s: math.hypot(s[1][0] - s[0][0], s[1][1] - s[0][1]))
                where = f" (e.g. at e={longest[0][0] + ctx.origin[0]:.1f} n={longest[0][1] + ctx.origin[1]:.1f})"
            texts.append(f"{building.id} {info['fraction'] * 100:.0f} % of {info['feature_m']:.0f} m roof edges are raster "
                         f"steps{where}: replace each staircase by one straight edge")
    if not values:
        raise Skip("no building with roof faces")
    details = "roof edges are straight (no raster staircase)" if not bad else "; ".join(texts[:6])
    total_stair = sum(item["stair_m"] for item in stats.values())
    total_feature = sum(item["feature_m"] for item in stats.values())
    return result("outdoor.roof_edges_straight", float(np.average(values, weights=lengths)), not bad, details, bad,
                  metrics={"buildings": len(values), "bad": len(bad), "stair_fraction": round(total_stair / max(total_feature, 1e-9), 4),
                           "feature_m": round(total_feature, 1)})


# --------------------------------------------------------------------------------------------- phantoms, duplicates

def _inside_share(line_or_polygon: Any, area: Any) -> float:
    if line_or_polygon is None or area is None:
        return 0.0
    if line_or_polygon.geom_type in ("LineString", "MultiLineString"):
        total = line_or_polygon.length
        return float(line_or_polygon.intersection(area).length / total) if total > 0 else 0.0
    total = line_or_polygon.area
    return float(line_or_polygon.intersection(area).area / total) if total > 0 else 0.0


def check_no_phantoms(ctx: OutdoorContext) -> Check:
    from shapely.geometry import Point

    roofs = ctx.building_union.buffer(-0.3) if ctx.building_union is not None else None
    bad: list[str] = []
    texts: list[str] = []
    checked = 0
    for kind in ("fence", "curb", "site_wall", "tree", "manhole"):
        for element in ctx.of(kind):
            if str(getattr(element, "provenance", "script")) not in ("script", ""):
                support_ok = True
            else:
                support_ok = None
            checked += 1
            params = element.params
            evidence = element.evidence or {}
            problem = None
            if kind in ("fence", "curb", "site_wall"):
                geometry = _line(getattr(params, "axis", None))
                if geometry is None and kind == "site_wall":
                    geometry = polygon_of(getattr(params, "footprint", None) or [])
                railing = bool(evidence.get("railing")) or any(word in str(element.name or "").lower() for word in ("geländer", "railing"))
                if roofs is not None and geometry is not None and _inside_share(geometry, roofs) >= 0.5 and not (kind == "fence" and railing):
                    problem = f"{kind} on a roof"
            elif kind == "tree":
                xy = getattr(params, "trunk_xy", None)
                if roofs is not None and xy and roofs.contains(Point(xy[0], xy[1])):
                    problem = "tree inside a building footprint"
            if problem is None and support_ok is None:
                points = evidence.get("points")
                if points is None:
                    points = (element.metrics.point_count if getattr(element, "metrics", None) is not None else None)
                minimum = {"fence": 10, "curb": 10, "site_wall": 10, "tree": 30, "manhole": 20}[kind]
                if points is not None and float(points) < minimum:
                    problem = f"only {int(points)} supporting points"
            if problem:
                bad.append(element.id)
                texts.append(f"{element.id}: {problem}")
    if checked == 0:
        raise Skip("no fences, curbs, site walls, trees or manholes")
    details = "no phantom objects" if not bad else f"{len(bad)} phantom object(s): " + "; ".join(texts[:8])
    return result("outdoor.no_phantoms", ratio_score(len(bad), checked), not bad, details, bad,
                  metrics={"checked": checked, "bad": len(bad)})


def check_no_duplicates(ctx: OutdoorContext) -> Check:
    pairs: list[tuple[str, str]] = []
    checked = 0
    for kind in ("curb", "fence", "site_wall"):
        lines = [(element.id, _line(getattr(element.params, "axis", None))) for element in ctx.of(kind)]
        lines = [(element_id, line) for element_id, line in lines if line is not None and line.length >= 0.5]
        checked += len(lines)
        for i, (first_id, first) in enumerate(lines):
            zone = first.buffer(0.3)
            for second_id, second in lines[i + 1:]:
                if not zone.intersects(second):
                    continue
                shorter, longer = (first, second) if first.length <= second.length else (second, first)
                share = float(shorter.intersection(longer.buffer(0.3)).length / shorter.length)
                if share >= 0.7:
                    pairs.append((first_id, second_id))
    if checked == 0:
        raise Skip("no curbs, fences or site walls")
    ids = sorted({item for pair in pairs for item in pair})
    details = "no duplicates" if not pairs else "objects on top of each other: " + "; ".join(f"{a} + {b}" for a, b in pairs[:6])
    return result("outdoor.no_duplicates", ratio_score(len(ids), checked), not pairs, details, ids,
                  metrics={"checked": checked, "pairs": len(pairs)})


def check_no_degenerate(ctx: OutdoorContext) -> Check:
    bad: list[str] = []
    texts: list[str] = []
    checked = 0
    for element in ctx.scene.elements.values():
        kind = _kind(element)
        if kind in ("wall",):
            continue
        checked += 1
        problem = None
        mesh = _mesh(element)
        if mesh is not None:
            vertices, triangles = mesh
            if not np.all(np.isfinite(vertices)):
                problem = "non-finite vertices"
            elif float(np.ptp(vertices[:, :2], axis=0).max(initial=0.0)) > 2000.0 and kind != "terrain":
                problem = f"extent {float(np.ptp(vertices[:, :2], axis=0).max()):.0f} m"
            elif kind == "pavement":
                polygon = ctx.pavement_polygons.get(element.id)
                if polygon is None or polygon.area < 0.5:
                    problem = f"zero-area pavement ({0.0 if polygon is None else polygon.area:.2f} m2)"
            elif kind == "building":
                roles = np.asarray(getattr(element.params, "face_roles", None) or [])
                height = float(np.ptp(vertices[:, 2]))
                if not np.any(roles == 2):
                    problem = "building without roof faces"
                elif not 2.0 <= height <= 150.0:
                    problem = f"building height {height:.1f} m"
        elif kind in ("fence", "curb"):
            line = _line(getattr(element.params, "axis", None))
            if line is None or line.length < 0.2:
                problem = "axis shorter than 0.2 m"
        elif kind == "tree":
            height = getattr(element.params, "height", None)
            if height is None or not 1.0 <= float(height) <= 60.0:
                problem = f"tree height {height}"
        elif kind == "site_wall":
            top, base = getattr(element.params, "top_z", None), getattr(element.params, "base_z", None)
            if top is not None and base is not None and float(top) - float(base) <= 0.05:
                problem = f"site wall height {float(top) - float(base):.2f} m"
        if problem:
            bad.append(element.id)
            texts.append(f"{element.id}: {problem}")
    if checked == 0:
        raise Skip("empty scene")
    details = "no degenerate objects" if not bad else "; ".join(texts[:8])
    return result("outdoor.no_degenerate", ratio_score(len(bad), checked), not bad, details, bad,
                  metrics={"checked": checked, "bad": len(bad)})


def check_qa_cad(ctx: OutdoorContext) -> Check:
    if ctx.project is None:
        raise Skip("no project directory")
    path = ctx.project / "products" / "environment" / "qa_cad_report.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Skip("no CAD QA report yet") from None
    if isinstance(rows, dict):
        rows = rows.get("results") or rows.get("rules") or []
    rows = [row for row in rows if isinstance(row, dict)]
    if not rows:
        raise Skip("empty CAD QA report")
    if ctx.scene_file is not None and (mtime(path) or 0.0) < (mtime(ctx.scene_file) or 0.0) - 1.0:
        ctx.notes.append("the CAD QA report is older than the scene")
    failed = [row for row in rows if not row.get("ok")]
    texts = [f"{row.get('rule')}: {json.dumps(row.get('value'), ensure_ascii=False)[:80]}" for row in failed[:6]]
    offenders = [str(item) for row in failed for item in (row.get("offenders") or [])[:5] if isinstance(item, (str, int))]
    details = f"all {len(rows)} CAD QA rules pass" if not failed else f"{len(failed)} of {len(rows)} CAD QA rules fail: " + "; ".join(texts)
    return result("outdoor.qa_cad", ratio_score(len(failed), len(rows)), not failed, details, offenders,
                  metrics={"rules": len(rows), "failed": len(failed)})


FUNCTIONS = {
    "outdoor.surface_under_vehicles": check_surface_under_vehicles,
    "outdoor.surface_no_holes": check_surface_no_holes,
    "outdoor.labels": check_labels,
    "outdoor.roof_edges_straight": check_roof_edges_straight,
    "outdoor.no_phantoms": check_no_phantoms,
    "outdoor.no_duplicates": check_no_duplicates,
    "outdoor.no_degenerate": check_no_degenerate,
    "outdoor.qa_cad": check_qa_cad,
}


def _register_v2() -> None:
    """The v2 checks against the working cloud live in outdoor_fit."""
    from samcloud.assistant.quality import outdoor_fit

    FUNCTIONS.update({
        "outdoor.roof_fit": outdoor_fit.check_roof_fit,
        "outdoor.building_closed_bottom": outdoor_fit.check_building_closed_bottom,
        "outdoor.facade_windows": outdoor_fit.check_facade_windows,
        "outdoor.fence_continuity": outdoor_fit.check_fence_continuity,
        "outdoor.pavement_boundary_fit": outdoor_fit.check_pavement_boundary_fit,
    })
    from samcloud.assistant.quality import realism_checks

    FUNCTIONS.update(realism_checks.OUTDOOR_FUNCTIONS)
    from samcloud.assistant.quality import outdoor_geometry  # Roofs, parapets, facades, corners, windows, terrain

    FUNCTIONS.update(outdoor_geometry.FUNCTIONS)
    from samcloud.assistant.quality import outdoor_facades  # Window rows / columns on every facade

    FUNCTIONS.update(outdoor_facades.FUNCTIONS)
    from samcloud.assistant.quality import outdoor_attributes  # Tree records, TIN slivers, IFC / DXF attributes

    FUNCTIONS.update(outdoor_attributes.FUNCTIONS)


_register_v2()


def load_scene(project: Path | None, scope: str, scene: Any = None) -> tuple[Any, Path | None]:
    """The scene to score: the given one (Scene or its dict), else the newest of ``scene.pkl`` and -- when the site has
    assistant edits -- ``products/assistant/site/scene.json``.  Never writes."""
    if scene is not None:
        if isinstance(scene, dict):
            from samcloud.bim.core.model import Scene

            return Scene.model_validate(scene), None
        return scene, None
    if project is None:
        raise FileNotFoundError("no project directory and no scene")
    from samcloud.assistant.domains.outdoor_scene import (
        edits_file, load_model_cached, load_pipeline_scene, raw_model_path, scene_pickle_path,
    )

    level = str(scope or "site")
    candidates: list[tuple[float, str, Path]] = []
    pickle_path = scene_pickle_path(project)
    if pickle_path.is_file():
        candidates.append((mtime(pickle_path) or 0.0, "pickle", pickle_path))
    model = raw_model_path(project, level)
    if edits_file(project, level).is_file() and model.is_file():
        candidates.append((mtime(model) or 0.0, "json", model))
    if not candidates:
        raise FileNotFoundError("no outdoor scene (scene.pkl) in the project")
    _stamp, source, path = max(candidates, key=lambda item: item[0])
    return (load_pipeline_scene(project) if source == "pickle" else load_model_cached(path)), path


__all__ = ["FUNCTIONS", "OutdoorContext", "load_scene", "roof_staircase", "stair_score", "vehicle_footprints"]
