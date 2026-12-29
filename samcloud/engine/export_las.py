# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Stream a classified binary PLY to a LAS 1.4 file."""

import argparse
import json
import logging
import sys
from pathlib import Path
from time import monotonic
from typing import Callable

import laspy
import numpy as np
from pyproj import CRS, Transformer

if not __package__:  # run as a plain script by pipeline.py
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
from samcloud.pointcloud.georeference import (
    enu_to_target,
    export_height_system,
    export_target_crs,
    format_residuals,
    load_georeference,
    require_export_grids,
    strict_transformer,
)
from samcloud.classification.profiles import NEVER_CLASSIFIED_ID, profile_for_engine, write_profile_sidecar
from samcloud.classification.custom import migrate_classes_config

LOGGER = logging.getLogger(__name__)

PLY_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("scalar_class", "u1"),
    ]
)

# LAS class codes used by Cyclone 3DR. Standard ASPRS classes are used whenever
# one describes the semantic class. The remaining classes use the Cyclone
# recommended user-defined range starting at 66.
LEGACY_CLASSIFICATION_CODE_SETS = {
    "outdoor": np.array(
        [
            0, 2, 11, 66, 67, 3, 5, 6, 68, 69, 70, 71, 72, 14, 73, 74, 9,
        ],
        dtype=np.uint8,
    ),
    "indoor": np.array(
        [
            0, 2, 75, 6, 76, 77, 78, 79, 80, 81, 82,
        ],
        dtype=np.uint8,
    ),
}

LIVE_FALLBACK_CODE_SETS = {
    "outdoor": np.array([1, 2, 11, 73, 74, 3, 5, 6, 91, 151, 84, 81, 77, 72, 14, 180, 9, 104, 105, 108, 109, 110, 75, 95, 82], dtype=np.uint8),
    "indoor": np.array([1, 180, 100, 101, 102, 103, 104, 105, 107, 108, 109, 110, 111, 112, 113, 114, 116, 117, 120, 121], dtype=np.uint8),
}


def read_ply_header(path: Path) -> tuple[int, int]:
    """Return the binary payload offset and vertex count of a supported PLY."""
    with path.open("rb") as source:
        header = bytearray()
        while not header.endswith(b"end_header\n"):
            line = source.readline()
            if not line:
                raise ValueError("PLY header is incomplete")
            header.extend(line)
            if len(header) > 65536:
                raise ValueError("PLY header is unexpectedly large")

        header_text = header.decode("ascii")
        if "format binary_little_endian 1.0" not in header_text:
            raise ValueError("Only binary_little_endian PLY files are supported")
        if "property uchar scalar_class" not in header_text:
            raise ValueError("PLY does not contain the scalar_class property")

        vertex_count = None
        for line in header_text.splitlines():
            fields = line.split()
            if len(fields) == 3 and fields[:2] == ["element", "vertex"]:
                vertex_count = int(fields[2])
                break
        if vertex_count is None:
            raise ValueError("PLY header does not contain a vertex count")

        return source.tell(), vertex_count


def classification_codes(config: dict, class_set: str) -> np.ndarray:
    """LAS code per class id: ``las_codes`` of classes.json (Nomivox) or the legacy Cyclone table."""
    if class_set not in config or class_set not in LEGACY_CLASSIFICATION_CODE_SETS:
        raise ValueError(f"Unsupported class set: {class_set}")
    codes = config.get("las_codes", {}).get(class_set)
    if codes is None:
        codes = LIVE_FALLBACK_CODE_SETS[class_set]
    if len(codes) != len(config[class_set]) + 1:
        raise ValueError(f"classes.json: las_codes.{class_set} needs one code per class plus unknown")
    return np.asarray(codes, dtype=np.uint8)


def load_class_mapping(path: Path, target_crs: str, class_set: str, engine: str = "sam3") -> dict[str, object]:
    """Build human-readable metadata from the pipeline class configuration."""
    config = migrate_classes_config(json.loads(path.read_text(encoding="utf-8")))
    profile = profile_for_engine(engine, class_set, config)
    mapping = profile.code_to_name()
    return {
        "classification_field": "classification",
        "coordinate_reference": export_target_crs(target_crs),
        "height_system": export_height_system(target_crs),
        "classification_scheme": "Cyclone 3DR / ASPRS LAS 1.4",
        "semantic_class_set": class_set,
        "model_profile": profile.name,
        "mode": class_set,
        "class_mapping": mapping,
    }


def export_las(
    input_path: Path,
    output_path: Path,
    classes_path: Path,
    chunk_size: int,
    source_crs: str,
    target_crs: str,
    class_set: str,
    georeference_path: Path | None = None,
    engine: str = "sam3",
    *,
    extra_dims: dict[str, np.ndarray] | None = None,
    clip_polygon_lv95=None,
    progress_file: Path | None = None,
) -> int:
    """Write a classified PLY as LAS 1.4 (LAZ when ``output_path`` ends with ``.laz``).

    ``extra_dims`` maps names to per-point arrays (PLY order) written as extra bytes
    (float -> float32, ints -> uint16/uint32, bool -> uint8).
    ``clip_polygon_lv95`` (shapely geometry in LV95 E/N) keeps only points inside it; the source PLY is never modified.
    Returns the number of points written.
    """
    payload_offset, vertex_count = read_ply_header(input_path)
    report = None
    if progress_file is not None:
        from samcloud.engine.pipeline import ProgressTracker

        tracker = ProgressTracker(progress_file)
        tracker.update(0, "Exporting LAS")
        last_write = monotonic()
        handled = 0
        total = 2 * vertex_count  # Both the offset calculation and the writer visit every input point.

        def report(count: int) -> None:
            nonlocal handled, last_write
            handled += count
            now = monotonic()
            if handled < total and now - last_write >= 1.0:
                tracker.update(100 * handled / total, "Exporting LAS")
                last_write = now

    extra_arrays = _prepare_extra_dims(extra_dims, vertex_count)
    output_crs = export_target_crs(target_crs)
    require_export_grids(target_crs)
    georeference = _load_georeference_for_export(source_crs, target_crs, georeference_path)
    transformer = _create_transformer(source_crs, output_crs, georeference is not None)
    config = migrate_classes_config(json.loads(Path(classes_path).read_text(encoding="utf-8")))
    profile = profile_for_engine(engine, class_set, config)
    codes = profile.codes_for_scalar_classes()
    metadata = json.dumps(
        load_class_mapping(classes_path, target_crs, class_set, engine), separators=(",", ":")
    ).encode("utf-8")

    header = laspy.LasHeader(point_format=7, version="1.4")
    header.scales = _las_scales(output_crs)
    header.offsets = _offsets_from_transformed_data(
        input_path, payload_offset, vertex_count, chunk_size, transformer, georeference, target_crs, report
    )
    if target_crs.upper() != "LOCAL":
        header.add_crs(CRS.from_user_input(output_crs))
    header.vlrs.append(
        laspy.VLR(
            user_id="colmap_sam",
            record_id=1,
            description="Semantic class mapping and height system",
            record_data=metadata,
        )
    )

    with input_path.open("rb") as probe:
        has_fine_term = "fine_term" in (_ply_vertex_dtype(probe).names or ())
    with input_path.open("rb") as probe:
        has_instance_id = "instance_id" in (_ply_vertex_dtype(probe).names or ())
    if has_fine_term:  # per-point fine SAM term (see fine_labels.json next to the PLY)
        header.add_extra_dim(laspy.ExtraBytesParams(name="fine_term", type=np.uint8, description="fine SAM term id"))
    if has_instance_id:
        header.add_extra_dim(laspy.ExtraBytesParams(name="instance_id", type=np.uint32, description="SAM object instance id"))

    for name, array in extra_arrays.items():
        header.add_extra_dim(laspy.ExtraBytesParams(name=name, type=array.dtype, description=name[:31]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    open_kwargs = {}
    if str(output_path).lower().endswith(".laz"):
        open_kwargs = {"do_compress": True, "laz_backend": laspy.LazBackend.Lazrs}
    written = 0
    consumed = 0
    clip_warned = False
    with input_path.open("rb") as source, laspy.open(output_path, mode="w", header=header, **open_kwargs) as destination:
        for points in _ply_chunks(source, payload_offset, vertex_count, chunk_size, report):
            raw_xyz = np.column_stack((points["x"], points["y"], points["z"]))
            xyz = _transform_xyz(raw_xyz, transformer, georeference, target_crs)
            keep = None
            if clip_polygon_lv95 is not None:
                keep = _clip_keep_mask(raw_xyz, xyz, georeference, source_crs, target_crs, clip_polygon_lv95)
                if keep is None and not clip_warned:
                    LOGGER.warning("no LV95 position available for the clip boundary; %s stays unclipped", output_path)
                    clip_warned = True
            chunk_extras = {name: array[consumed:consumed + len(points)] for name, array in extra_arrays.items()}
            consumed += len(points)
            if keep is not None:
                points, xyz = points[keep], xyz[keep]
                chunk_extras = {name: array[keep] for name, array in chunk_extras.items()}
            count = len(points)
            if count == 0:
                continue

            las_points = laspy.ScaleAwarePointRecord.zeros(count, header=header)
            las_points.x = xyz[:, 0]
            las_points.y = xyz[:, 1]
            las_points.z = xyz[:, 2]
            las_points.red = points["red"].astype(np.uint16) * 257
            las_points.green = points["green"].astype(np.uint16) * 257
            las_points.blue = points["blue"].astype(np.uint16) * 257
            scalar_classes = points["scalar_class"]
            non_sentinel = scalar_classes != NEVER_CLASSIFIED_ID
            if scalar_classes[non_sentinel].max(initial=0) >= len(codes):
                raise ValueError("PLY contains a class ID not defined by this export")
            classifications = np.full(count, profile.point_states["never_classified"], dtype=np.uint8)
            classifications[non_sentinel] = codes[scalar_classes[non_sentinel]]
            las_points.classification = classifications
            las_points.return_number = np.ones(count, dtype=np.uint8)
            las_points.number_of_returns = np.ones(count, dtype=np.uint8)
            if has_fine_term:
                las_points.fine_term = points["fine_term"]
            if has_instance_id:
                las_points.instance_id = points["instance_id"]
            for name, array in chunk_extras.items():
                setattr(las_points, name, array)
            written += count
            destination.write_points(las_points)

    write_profile_sidecar(output_path, profile, class_set, class_set)
    if progress_file is not None:
        tracker.update(100, "Exporting LAS")

    if georeference is not None:
        print(f"Georeference residuals: {format_residuals(georeference)}")
    print(f"Export height system: {export_height_system(target_crs)}")

    if clip_polygon_lv95 is not None:
        print(f"Clipped to processing boundary: {written:,} of {vertex_count:,} points kept")
    return written


def _clip_keep_mask(raw_xyz, transformed, georeference, source_crs: str, target_crs: str, polygon) -> np.ndarray | None:
    """Mask of chunk points inside the LV95 ``polygon``; ``None`` when no LV95 position can be derived.

    A ``_LocalClip`` (camera hull of an unreferenced project, cloud units) is applied to the raw PLY coordinates."""
    from shapely import contains_xy

    if isinstance(polygon, _LocalClip):
        return np.asarray(contains_xy(polygon.geometry, raw_xyz[:, 0].astype(np.float64), raw_xyz[:, 1].astype(np.float64)), bool)
    if target_crs.upper().startswith("EPSG:2056"):
        xy = transformed[:, :2]
    elif source_crs.upper().startswith("EPSG:2056") and georeference is None:
        xy = raw_xyz[:, :2]
    elif georeference is not None:
        xy = enu_to_target(raw_xyz, georeference, "EPSG:2056")[:, :2]
    else:
        return None
    return np.asarray(contains_xy(polygon, xy[:, 0].astype(np.float64), xy[:, 1].astype(np.float64)), bool)


def clip_ply(input_path: Path, output_path: Path, keep_fn, chunk_size: int = 1_000_000) -> tuple[int, int]:
    """Stream a binary PLY into ``output_path`` keeping the vertices for which ``keep_fn(xyz_float64) -> bool mask`` is true.

    The vertex layout (all properties, e.g. ``instance_id``/``fine_term``) is preserved byte for byte; the source is
    only read. Returns ``(points_before, points_after)``.
    """
    payload_offset, vertex_count = read_ply_header(input_path)
    with input_path.open("rb") as probe:
        header = probe.read(payload_offset).decode("ascii")
    if "property list" in header:
        raise ValueError("PLY with list properties cannot be clipped")
    masks: list[np.ndarray] = []
    with input_path.open("rb") as source:
        for points in _ply_chunks(source, payload_offset, vertex_count, chunk_size):
            xyz = np.column_stack((points["x"], points["y"], points["z"])).astype(np.float64)
            masks.append(np.asarray(keep_fn(xyz), bool))
    kept = int(sum(int(mask.sum()) for mask in masks))
    lines = [f"element vertex {kept}" if line.split()[:2] == ["element", "vertex"] else line for line in header.split("\n")]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("rb") as source, output_path.open("wb") as destination:
        destination.write("\n".join(lines).encode("ascii"))
        for points, mask in zip(_ply_chunks(source, payload_offset, vertex_count, chunk_size), masks):
            destination.write(points[mask].tobytes())
    return vertex_count, kept


def _prepare_extra_dims(extra_dims: dict[str, np.ndarray] | None, count: int) -> dict[str, np.ndarray]:
    """Validate extra-dimension arrays and cast them to LAS-friendly dtypes."""
    prepared: dict[str, np.ndarray] = {}
    for name, values in (extra_dims or {}).items():
        array = np.asarray(values)
        if array.shape != (count,):
            raise ValueError(f"extra dim {name!r} needs shape ({count},), got {array.shape}")
        if array.dtype == np.bool_:
            array = array.astype(np.uint8)
        elif array.dtype.kind == "f":
            array = array.astype(np.float32)
        elif array.dtype.kind in "iu":
            array = array.astype(np.uint16 if array.dtype.itemsize <= 2 and array.dtype.kind == "u" else np.uint32)
        else:
            raise ValueError(f"extra dim {name!r}: unsupported dtype {array.dtype}")
        prepared[name] = array
    return prepared


def _create_transformer(
    source_crs: str,
    target_crs: str,
    has_georeference: bool = False,
) -> Transformer | None:
    """Return a transformer or validate that no transformation is required."""
    source = source_crs.upper()
    target = target_crs.upper()
    if source == target:
        return None
    if source == "LOCAL":
        if has_georeference:
            return None
        raise ValueError(
            "This project is in LOCAL coordinates and has no GPS georeference. "
            "It must be exported as LOCAL; georeferencing via control points is not available yet."
        )
    if target == "LOCAL":
        raise ValueError("A defined CRS cannot be transformed to LOCAL coordinates")
    return strict_transformer(source_crs, target_crs)


def _load_georeference_for_export(
    source_crs: str,
    target_crs: str,
    georeference_path: Path | None,
) -> dict[str, object] | None:
    if source_crs.upper() != "LOCAL" or georeference_path is None:
        return None
    path = Path(georeference_path)
    if target_crs.upper() == "LOCAL":  # only a laser scan in its own local system gets its origin back
        georeference = load_georeference(path) if path.is_file() else {}
        return georeference if georeference.get("crs") == "LOCAL" else None
    if not path.is_file():
        raise ValueError(f"Georeference file was not found: {path}")
    return load_georeference(path)


_PLY_SCALAR_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "<i2", "int16": "<i2",
    "ushort": "<u2", "uint16": "<u2", "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}


def _ply_vertex_dtype(source) -> np.dtype:
    """Vertex record layout declared in the PLY header (extra properties such as ``fine_term`` allowed).

    Falls back to :data:`PLY_DTYPE` when the header declares something this reader does not know.
    """
    position = source.tell()
    try:
        source.seek(0)
        fields: list[tuple[str, str]] = []
        in_vertex = False
        while True:
            line = source.readline()
            if not line:
                return PLY_DTYPE
            words = line.decode("ascii", errors="replace").split()
            if not words:
                continue
            if words[0] == "end_header":
                break
            if words[0] == "element":
                in_vertex = words[1] == "vertex"
            elif words[0] == "property" and in_vertex:
                if words[1] == "list" or words[1] not in _PLY_SCALAR_TYPES:
                    return PLY_DTYPE
                fields.append((words[2], _PLY_SCALAR_TYPES[words[1]]))
        names = [name for name, _kind in fields]
        if not fields or any(name not in names for name in PLY_DTYPE.names):
            return PLY_DTYPE
        return np.dtype(fields)
    finally:
        source.seek(position)


def _ply_chunks(source, payload_offset: int, vertex_count: int, chunk_size: int,
                report: Callable[[int], None] | None = None):
    dtype = _ply_vertex_dtype(source)
    source.seek(payload_offset)
    remaining = vertex_count
    while remaining:
        count = min(chunk_size, remaining)
        data = source.read(count * dtype.itemsize)
        if len(data) != count * dtype.itemsize:
            raise ValueError("PLY data ended before all declared vertices were read")
        yield np.frombuffer(data, dtype=dtype)
        if report is not None:
            report(count)  # The caller has processed the chunk, including any points clipped out.
        remaining -= count


def _transform_xyz(
    xyz: np.ndarray,
    transformer: Transformer | None,
    georeference: dict[str, object] | None,
    target_crs: str,
) -> np.ndarray:
    if georeference is not None:
        return enu_to_target(xyz, georeference, target_crs)
    if transformer is None:
        return xyz
    x, y, z = transformer.transform(xyz[:, 0], xyz[:, 1], xyz[:, 2])
    return np.column_stack((x, y, z))


def _offsets_from_transformed_data(
    input_path: Path,
    payload_offset: int,
    vertex_count: int,
    chunk_size: int,
    transformer: Transformer | None,
    georeference: dict[str, object] | None,
    target_crs: str,
    report: Callable[[int], None] | None = None,
) -> np.ndarray:
    minimum: np.ndarray | None = None
    with input_path.open("rb") as source:
        for points in _ply_chunks(source, payload_offset, vertex_count, chunk_size, report):
            xyz = np.column_stack((points["x"], points["y"], points["z"]))
            transformed = _transform_xyz(xyz, transformer, georeference, target_crs)
            if not np.all(np.isfinite(transformed)):
                raise ValueError("Coordinate transformation produced non-finite values")
            chunk_minimum = transformed.min(axis=0)
            minimum = chunk_minimum if minimum is None else np.minimum(minimum, chunk_minimum)
    if minimum is None:
        raise ValueError("PLY contains no vertices")
    return np.floor(minimum)


def _las_scales(target_crs: str) -> np.ndarray:
    """Return LAS scales appropriate for geographic or metre-based coordinates."""
    if target_crs.upper() == "LOCAL":
        return np.array([0.001, 0.001, 0.001])
    if CRS.from_user_input(target_crs).is_geographic:
        return np.array([1e-7, 1e-7, 0.001])
    return np.array([0.001, 0.001, 0.001])


class _LocalClip:
    """Clip polygon in the cloud units of an unreferenced (LOCAL) PLY (not an LV95 geometry)."""

    def __init__(self, geometry) -> None:
        self.geometry = geometry


def _load_clip_geojson(path: Path | None):
    """Union of all geometries of a GeoJSON file, or ``None`` without a path.

    A file marked ``LOCAL`` (``units_per_metre`` property) holds metres of an unreferenced model: returned as ``_LocalClip``
    scaled to cloud units."""
    if path is None:
        return None
    from shapely.affinity import scale as scale_geometry
    from shapely.geometry import shape
    from shapely.ops import unary_union

    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if ((document.get("crs") or {}).get("properties") or {}).get("name") == "LOCAL":
        features = [f for f in document.get("features", []) if f.get("geometry")]
        units = float((features[0].get("properties") or {}).get("units_per_metre", 1.0)) if features else 1.0
        union = unary_union([shape(f["geometry"]) for f in features])
        return _LocalClip(scale_geometry(union, xfact=units, yfact=units, origin=(0.0, 0.0)))
    return unary_union([shape(feature["geometry"]) for feature in document.get("features", []) if feature.get("geometry")])


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a classified PLY as LAS 1.4")
    parser.add_argument("--input", required=True, type=Path, help="classified PLY with scalar_class")
    parser.add_argument("--output", required=True, type=Path, help="destination LAS path")
    parser.add_argument("--classes-json", required=True, type=Path, help="pipeline class configuration")
    parser.add_argument("--class-set", choices=("outdoor", "indoor"), default="outdoor",
                        help="semantic class set used in the PLY")
    parser.add_argument("--engine", choices=("sam3", "flurseg"), default="sam3", help="model profile used for the PLY")
    parser.add_argument("--source-crs", default="LOCAL", help="CRS of the input point cloud, for example EPSG:2056")
    parser.add_argument("--target-crs", default="LOCAL", help="CRS written to LAS, for example EPSG:2056")
    parser.add_argument("--georeference", type=Path, default=None,
                        help="ENU-to-ECEF georeference JSON for LOCAL GPS-aligned projects")
    parser.add_argument("--chunk-size", type=int, default=1_000_000, help="points written per batch")
    parser.add_argument("--progress-file", type=Path, help="write progress for a standalone LAS export")
    parser.add_argument("--clip-geojson", type=Path, default=None,
                        help="LV95 boundary GeoJSON; only points inside it are written (outdoor/drone projects)")
    args = parser.parse_args()

    if args.chunk_size < 1:
        parser.error("--chunk-size must be at least 1")
    from samcloud.core.processes import record_run

    output = args.output.resolve()
    if output.parent.name == "classified" and output.parent.parent.name == "products":
        record_run(output.parent.parent, "splat")
    count = export_las(
        args.input,
        args.output,
        args.classes_json,
        args.chunk_size,
        args.source_crs,
        args.target_crs,
        args.class_set,
        args.georeference,
        args.engine,
        clip_polygon_lv95=_load_clip_geojson(args.clip_geojson),
        progress_file=args.progress_file,
    )
    print(f"Wrote {count:,} classified points to {args.output}")


if __name__ == "__main__":
    main()
