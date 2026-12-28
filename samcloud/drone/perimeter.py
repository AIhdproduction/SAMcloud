# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Area-of-interest (perimeter) from a KML polygon, used to limit the outdoor products."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from shapely import contains_xy
from shapely.geometry import MultiPolygon, Polygon, mapping
from shapely.ops import unary_union

from samcloud.drone.contracts import LocalFrame, PointSet

logger = logging.getLogger(__name__)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _ring(element: ET.Element) -> list[tuple[float, float]]:
    coords = next((c for c in element.iter() if _local(c.tag) == "coordinates"), None)
    out: list[tuple[float, float]] = []
    for token in (coords.text or "").split() if coords is not None else []:
        parts = token.split(",")
        if len(parts) >= 2:
            out.append((float(parts[0]), float(parts[1])))
    return out


def load_perimeter_kml(path) -> Polygon | MultiPolygon:
    """Parse all KML Polygons (also inside MultiGeometry; outer and inner rings) into one WGS84 (lon, lat) geometry."""
    root = ET.parse(str(path)).getroot()
    polygons: list[Polygon] = []
    for node in root.iter():
        if _local(node.tag) != "Polygon":
            continue
        outer = inner = None
        holes = []
        for child in node:
            kind = _local(child.tag)
            if kind == "outerBoundaryIs":
                outer = _ring(child)
            elif kind == "innerBoundaryIs":
                holes.append(_ring(child))
        if outer and len(outer) >= 3:
            polygons.append(Polygon(outer, [h for h in holes if len(h) >= 3]))
    if not polygons:
        raise ValueError(f"no Polygon found in KML {path}")
    merged = unary_union([p if p.is_valid else p.buffer(0) for p in polygons])
    return merged


def perimeter_to_local(poly_wgs84, frame: LocalFrame):
    """WGS84 lon/lat geometry -> EPSG:2056 -> local metric frame (XY only)."""
    from pyproj import Transformer
    from shapely.ops import transform

    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{int(frame.epsg)}", always_xy=True)
    origin = np.asarray(frame.origin_lv95, float)

    def fn(x, y, z=None):
        e, n = tr.transform(np.asarray(x, float), np.asarray(y, float))
        return np.asarray(e) - origin[0], np.asarray(n) - origin[1]

    return transform(fn, poly_wgs84)


def clip_pointset(ps: PointSet, poly_local, buffer_m: float = 0.0) -> tuple[PointSet, np.ndarray]:
    """Keep points inside ``poly_local`` grown by ``buffer_m``; returns (subset, boolean mask)."""
    area = poly_local.buffer(buffer_m) if buffer_m else poly_local
    mask = np.asarray(contains_xy(area, ps.xyz[:, 0], ps.xyz[:, 1]), bool)
    return ps.subset(mask), mask


def find_project_perimeter(project_dir, override=None) -> Path | None:
    """Locate a perimeter KML: config override, then inputs/survey/*.kml, then inputs/*.kml."""
    project = Path(project_dir)
    if override:
        p = Path(override)
        p = p if p.is_absolute() else project / p
        return p if p.is_file() else None
    for folder in (project / "inputs" / "survey", project / "inputs"):
        found = sorted(folder.glob("*.kml")) if folder.is_dir() else []
        if found:
            return found[0]
    return None


def write_perimeter_geojson(poly_local, frame: LocalFrame, path) -> None:
    """Store the exact perimeter as GeoJSON: LV95 for referenced frames, local metres (crs ``LOCAL``) otherwise.

    Local coordinates stay on the axes of the cloud, which is what this file clips (no scan origin added)."""
    from shapely.affinity import translate

    lv95 = poly_local if frame.epsg is None else translate(poly_local, float(frame.origin_lv95[0]), float(frame.origin_lv95[1]))
    crs = "EPSG:2056" if frame.epsg is not None else "LOCAL"
    doc = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": crs}},
           "features": [{"type": "Feature", "properties": {"name": "perimeter", "area_m2": float(lv95.area),
                                                         **({} if frame.epsg is not None else {"units_per_metre": float(frame.units_per_metre)})},
                         "geometry": mapping(lv95)}]}
    Path(path).write_text(json.dumps(doc), encoding="utf-8")


def camera_positions_lv95(project_dir) -> np.ndarray:
    """Camera positions (N, 2) in LV95 E, N from ``products/gps_ref.txt`` (``name lat lon alt``, WGS84)."""
    from pyproj import Transformer

    path = Path(project_dir) / "products" / "gps_ref.txt"
    if not path.is_file():
        return _placed_cameras_lv95(Path(project_dir))
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 4:
            try:
                rows.append((float(parts[-2]), float(parts[-3])))  # lon, lat
            except ValueError:
                continue
    if not rows:
        return np.zeros((0, 2))
    lonlat = np.asarray(rows, float)
    e, n = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True).transform(lonlat[:, 0], lonlat[:, 1])
    return np.column_stack([e, n])


def _placed_cameras_lv95(project: Path) -> np.ndarray:
    """Camera centres (N, 2) in LV95 of a model without camera GPS that control points placed; empty for any other."""
    from samcloud.drone.frames import enu_to_lv95
    from samcloud.pointcloud.georeference import georeference_is_control_point_based, load_georeference

    path = project / "products" / "georeference.json"
    if not georeference_is_control_point_based(path):
        return np.zeros((0, 2))
    centres = _model_centres(project)
    return enu_to_lv95(centres, load_georeference(path))[:, :2] if len(centres) else np.zeros((0, 2))


def camera_positions_local(project_dir, frame: LocalFrame) -> np.ndarray:
    """Registered camera centres (N, 2) in metres of an unreferenced (LOCAL) model: the final sparse model lives in the
    same axes as the cloud, so only the unit scale of the frame applies. Empty without a readable sparse model."""
    return _model_centres(Path(project_dir))[:, :2] / (float(frame.units_per_metre) or 1.0)


def _model_centres(project_dir: Path) -> np.ndarray:
    """Registered camera centres (N, 3) of the final sparse model, empty without a readable one."""
    from samcloud.core.sparse_model import resolve_sparse_model

    model = resolve_sparse_model(Path(project_dir) / "products" / "sparse")
    if model is None:
        return np.zeros((0, 3))
    try:
        import pycolmap

        rec = pycolmap.Reconstruction(model)
        centres = [np.asarray(rec.image(i).projection_center(), float) for i in rec.reg_image_ids()]
    except Exception as error:  # noqa: BLE001 - unreadable model: no hull, the cloud stays unclipped
        logger.warning("camera centres of %s unreadable: %s", model, error)
        return np.zeros((0, 3))
    return np.asarray(centres, float).reshape(-1, 3)


def _camera_positions_plan(project_dir, frame: LocalFrame) -> np.ndarray:
    """Camera positions (N, 2) in the local plan frame: GPS reference (referenced) or sparse-model centres (LOCAL)."""
    if frame.epsg is None:
        return camera_positions_local(project_dir, frame)
    cams = camera_positions_lv95(project_dir)
    return cams - np.asarray(frame.origin_lv95[:2], float)


def camera_hull_boundary(project_dir, frame: LocalFrame, buffer_m: float = 10.0) -> Polygon | None:
    """Convex hull of the camera positions in the local plan frame, buffered outward by ``buffer_m``.

    Referenced frames take the GPS reference (``products/gps_ref.txt``), LOCAL frames the sparse-model camera centres."""
    from shapely.geometry import MultiPoint

    local = _camera_positions_plan(project_dir, frame)
    if len(local) == 0:
        return None
    return MultiPoint(local).convex_hull.buffer(float(buffer_m))


def processing_boundary(project_dir, frame: LocalFrame, config: dict) -> tuple[Polygon | MultiPolygon | None, dict]:
    """Resolve the processing boundary from ``config['boundary']``; returns (local polygon or None, info)."""
    bcfg = (config or {}).get("boundary", {}) or {}
    mode = str(bcfg.get("mode", "camera_hull"))
    info: dict = {"mode": mode}
    if mode not in ("camera_hull", "perimeter", "intersection", "none"):
        raise ValueError(f"unknown boundary mode {mode!r}")
    if mode == "none":
        return None, info
    local = frame.epsg is None  # unreferenced model: only the camera hull works (the map perimeter needs a georeference)
    if local and mode == "perimeter":
        return None, {**info, "status": "skipped", "reason": "The map perimeter requires a georeference."}
    if local and mode in ("camera_hull", "intersection"):
        # a metre buffer in a cloud of unknown unit would cut at an arbitrary distance: only with a known scale
        from samcloud.core.metric_scale import metric_scale_decision

        scale = metric_scale_decision(project_dir, use_evidence=True, with_estimate=True)
        if not scale.known_scale:
            return None, {**info, "status": "skipped", "scale": "unknown",
                          "reason": f"Unknown cloud scale ({scale.detail}): a metre buffer around the cameras would be arbitrary. "
                                    "Set settings.scale in the project, or scale the model (AprilTag, DXF scale); the map perimeter "
                                    "needs a georeference."}
        info["scale_source"] = scale.source
        if scale.estimated:
            info.update(scale_estimated=True, scale_uncertainty=scale.relative_uncertainty)
    hull = per = None
    if mode in ("camera_hull", "intersection"):
        cams = _camera_positions_plan(project_dir, frame)
        info["cameras"] = int(len(cams))
        if len(cams):
            from shapely.geometry import MultiPoint

            hull = MultiPoint(cams).convex_hull.buffer(float(bcfg.get("buffer_m", 10.0)))
        elif local:
            return None, {**info, "status": "skipped",
                          "reason": "No registered camera positions for the camera hull (the map perimeter needs a georeference)."}
    if mode in ("perimeter", "intersection") and not local:
        kml = find_project_perimeter(project_dir, bcfg.get("perimeter_path"))
        if kml is not None:
            per = perimeter_to_local(load_perimeter_kml(kml), frame)
            if mode == "perimeter" and float(bcfg.get("perimeter_buffer_m", 2.0)):
                per = per.buffer(float(bcfg.get("perimeter_buffer_m", 2.0)))
            info["perimeter_source"] = str(kml)
    parts = [p for p in (hull, per) if p is not None]
    if not parts:
        info["warning"] = "no boundary source found; unclipped"
        return None, info
    poly = parts[0] if len(parts) == 1 else parts[0].intersection(parts[1])
    if poly.is_empty:
        info["warning"] = "boundary empty; unclipped"
        return None, info
    info["area_m2"] = round(float(poly.area), 2)
    return poly, info


def mask_geotiff_outside(path, poly_lv95) -> None:
    """Set raster cells outside ``poly_lv95`` (LV95 geometry) to the file's nodata (float rasters only)."""
    import rasterio
    from rasterio.features import geometry_mask

    with rasterio.open(path, "r+") as src:
        if src.nodata is None or not np.issubdtype(np.dtype(src.dtypes[0]), np.floating):
            return
        outside = geometry_mask([mapping(poly_lv95)], out_shape=src.shape, transform=src.transform, invert=False)
        for band in range(1, src.count + 1):
            data = src.read(band)
            data[outside] = src.nodata
            src.write(data, band)


# ----------------------------------------------------------------------------------------
# point cloud product clipping (frame-aware, shared by LAZ/LAS export and the viewer)
# ----------------------------------------------------------------------------------------

BOUNDARY_GEOJSON = Path("products") / "environment" / "boundary.geojson"


def project_is_outdoor(project_dir) -> bool:
    """True for outdoor/drone projects (class set ``outdoor`` or capture type ``drone_gps``); indoor projects never clip."""
    import yaml

    path = Path(project_dir) / "project.samcloud.yml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError, yaml.YAMLError):
        return True  # class set default of a new project is outdoor
    settings = data.get("settings") or {}
    class_set = str(((settings.get("classification") or {}).get("class_set")) or "outdoor")
    capture = str(((data.get("acquisition") or {}).get("type")) or "")
    if class_set == "indoor":
        return False
    return class_set == "outdoor" or capture == "drone_gps"


def clip_point_cloud_enabled(config: dict | None = None) -> bool:
    """Value of ``environment.clip_point_cloud`` (default true)."""
    if config is None:
        from samcloud.drone.contracts import load_drone_config

        config = load_drone_config()
    return bool(((config or {}).get("environment") or {}).get("clip_point_cloud", True))


def load_boundary_lv95(project_dir):
    """Processing boundary in LV95 (``products/environment/boundary.geojson``) or ``None``."""
    from shapely.geometry import shape

    path = Path(project_dir) / BOUNDARY_GEOJSON
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if ((doc.get("crs") or {}).get("properties") or {}).get("name", "EPSG:2056") != "EPSG:2056":
            return None  # a LOCAL boundary (unreferenced model) has no LV95 position
        geoms = [shape(f["geometry"]) for f in doc.get("features", []) if f.get("geometry")]
    except (OSError, ValueError, KeyError):
        logger.warning("boundary %s is unreadable; point cloud stays unclipped", path)
        return None
    geoms = [g for g in geoms if not g.is_empty]
    if not geoms:
        return None
    return geoms[0] if len(geoms) == 1 else unary_union(geoms)


def clip_polygon_lv95(project_dir, config: dict | None = None):
    """LV95 clip polygon for the user-facing point cloud products, or ``None`` (indoor, switch off, no boundary)."""
    if not project_is_outdoor(project_dir) or not clip_point_cloud_enabled(config):
        return None
    return load_boundary_lv95(project_dir)


def load_boundary_local(project_dir):
    """Boundary of an unreferenced (LOCAL) project in CLOUD units (the metre polygon times ``units_per_metre``) or ``None``."""
    from shapely.affinity import scale as scale_geometry
    from shapely.geometry import shape

    path = Path(project_dir) / BOUNDARY_GEOJSON
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if ((doc.get("crs") or {}).get("properties") or {}).get("name") != "LOCAL":
            return None
        feats = [f for f in doc.get("features", []) if f.get("geometry")]
        geoms = [shape(f["geometry"]) for f in feats]
        units = float((feats[0].get("properties") or {}).get("units_per_metre", 1.0)) if feats else 1.0
    except (OSError, ValueError, KeyError):
        logger.warning("boundary %s is unreadable; point cloud stays unclipped", path)
        return None
    geoms = [g for g in geoms if not g.is_empty]
    if not geoms or not units > 0:
        return None
    return scale_geometry(unary_union(geoms), xfact=units, yfact=units, origin=(0.0, 0.0))


def clip_polygon_local(project_dir, config: dict | None = None):
    """Camera hull of an unreferenced (LOCAL) outdoor project in cloud units for the user-facing products, or ``None``."""
    if not project_is_outdoor(project_dir) or not clip_point_cloud_enabled(config):
        return None
    return load_boundary_local(project_dir)


def cloud_clip_filter(project_dir, config: dict | None = None):
    """``keep(xyz_cloud) -> bool mask`` clipping a classified cloud (raw cloud axes) to the processing boundary, or ``None``.

    Georeferenced projects use the LV95 boundary through the ENU georeference; unreferenced (LOCAL) projects the camera hull
    in cloud units. ``None`` for indoor projects, with ``environment.clip_point_cloud`` off or without a boundary."""
    if not project_is_outdoor(project_dir) or not clip_point_cloud_enabled(config):
        return None
    polygon = load_boundary_lv95(project_dir)
    if polygon is not None:
        from samcloud.drone import frames

        georef = frames.project_georeference(project_dir)
        return lambda xyz: inside_mask_enu(xyz, georef, polygon)
    local = load_boundary_local(project_dir)
    if local is None:
        return None
    return lambda xyz: np.asarray(contains_xy(local, np.asarray(xyz, np.float64)[:, 0], np.asarray(xyz, np.float64)[:, 1]), bool)


def inside_mask_lv95(xy_lv95: np.ndarray, poly_lv95) -> np.ndarray:
    """Boolean mask of LV95 (E, N) points inside the polygon."""
    xy = np.asarray(xy_lv95, dtype=np.float64)
    return np.asarray(contains_xy(poly_lv95, xy[:, 0], xy[:, 1]), bool)


def inside_mask_enu(xyz_enu: np.ndarray, georef: dict, poly_lv95, chunk: int = 2_000_000) -> np.ndarray:
    """Mask of COLMAP-ENU points whose LV95 position lies inside ``poly_lv95`` (exact georeference, rotation included)."""
    from samcloud.drone import frames

    xyz = np.asarray(xyz_enu, dtype=np.float64).reshape(-1, 3)
    mask = np.empty(len(xyz), bool)
    for start in range(0, len(xyz), chunk):
        lv95 = frames.enu_to_lv95(xyz[start:start + chunk], georef)
        mask[start:start + chunk] = inside_mask_lv95(lv95[:, :2], poly_lv95)
    return mask
