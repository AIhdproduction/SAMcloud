# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Alignment of several recordings in one model: camera groups, matching pairs and the check of every recording.

``manifest`` is ``products/capture_sources.json`` (:mod:`samcloud.acquisition.recordings`).  A recording is adopted
only when it was really aligned with the others and does not blur the surfaces:

* fewer than ``MIN_REGISTERED_SHARE`` of its images in the common model -> ``not_aligned``: the few remaining images are
  most likely placed wrongly and are removed as well,
* several point layers at walls and other flat surfaces with the recording that are not there without it -> ``layered``.

Every decision ends up in ``reports/capture_sources.json``; nothing is left out silently.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from samcloud.acquisition.recordings import EQUIRECTANGULAR, image_units

REPORT_NAME = "capture_sources.json"
MIN_REGISTERED_SHARE = 0.30  # same limit as the whole-model check of the pipeline
COMPLETE_SHARE = 0.80
EXHAUSTIVE_MAX_IMAGES = 2000  # same limit as the exhaustive matching of 360 captures
NEIGHBOURING_UNITS = 10

# Surface patches of the layer check
PATCH_M = 1.0
MAX_PATCHES = 1500
MIN_PATCHES = 12
MAX_WIDER_M = 0.010  # typical wall this much thicker: layers too close to be counted one by one (about 2 cm apart)
MIN_EXTRA_LAYERED = 3  # flat pieces that must turn into several layers; fewer is chance when only few were found


def source_label(source: Mapping[str, Any]) -> str:
    return f"{source['id']} ({Path(str(source['path'])).name})"


# ------------------------------------------------------------------------------------- features / matching


def recording_camera_groups(manifest: Mapping[str, Any], images_root: Path) -> dict[str, int]:
    """One camera per recording, resolution and lens for all normal images (360 faces use the calibrated rig).

    A phone writes video and photos with different focal lengths, and its photo lenses share one resolution, so the
    EXIF focal length separates them. A shared camera for differently sized images makes COLMAP skip images.
    """
    keys: dict[tuple, int] = {}
    groups: dict[str, int] = {}
    for source in manifest["sources"]:
        if source["projection"] == EQUIRECTANGULAR:
            continue
        for image in source["images"]:
            lens = _exif_lens(images_root / image["name"]) if source["type"] == "photos" else image["source_path"]
            key = (source["id"], image["width"], image["height"], lens)
            groups[image["name"]] = keys.setdefault(key, len(keys))
    return groups


def _exif_lens(path: Path) -> tuple[str, ...]:
    from PIL import ExifTags, Image

    try:
        with Image.open(path) as image:
            exif = image.getexif()
            details = exif.get_ifd(ExifTags.IFD.Exif)
            return tuple(str(value or "") for value in (
                exif.get(ExifTags.Base.Model), details.get(ExifTags.Base.FocalLength),
                details.get(ExifTags.Base.FocalLengthIn35mmFilm)))
    except Exception:  # noqa: BLE001 - photos without readable EXIF share the camera of their size
        return ()


def matching_pairs(sources: Sequence[Mapping[str, Any]], budget: int = EXHAUSTIVE_MAX_IMAGES) -> list[tuple[str, str]]:
    """Image pairs for projects too large for "all with all" (about as many pairs as exhaustive matching of ``budget``).

    Neighbouring images of every recording, plus every image against key images spread evenly over all recordings:
    these close loops and connect the recordings with each other.
    """
    units = [image_units(source) for source in sources]
    total = sum(len(source["images"]) for source in sources)
    pairs: set[tuple[str, str]] = set()

    def add(first: Iterable[str], second: Iterable[str]) -> None:
        for a in first:
            for b in second:
                if a != b:
                    pairs.add((a, b) if a < b else (b, a))

    share = max(1, budget * budget // 2 // max(total, 1) // max(len(units), 1))  # key images per recording
    keys: list[list[str]] = []
    for source in units:
        size = max(len(unit) for unit in source)
        wanted = min(len(source), max(1, share // size))
        keys.extend(source[int(position)] for position in np.linspace(0, len(source) - 1, wanted))
    for source in units:
        for index, unit in enumerate(source):
            for other in source[index + 1:index + 1 + NEIGHBOURING_UNITS]:
                add(unit, other)
            for key in keys:
                if key is not unit:
                    add(unit, key)
    return sorted(pairs)


# ------------------------------------------------------------------------------------- alignment result


def registration_report(manifest: Mapping[str, Any], model: Path, other_models: Iterable[Path] = ()) -> dict[str, Any]:
    """Registered images, reprojection error and verdict of every recording in ``model``.

    360 recordings count panoramas (one aligned face aligns the whole rig). ``elsewhere`` counts images that were
    only aligned in another, separate part of the reconstruction.
    """
    import pycolmap

    reconstruction = pycolmap.Reconstruction(model)
    names = {image_id: reconstruction.image(image_id).name for image_id in reconstruction.reg_image_ids()}
    errors = {name: (0.0, 0) for name in names.values()}
    reconstruction.update_point_3d_errors()
    for point in reconstruction.points3D.values():
        for element in point.track.elements:
            name = names.get(element.image_id)
            if name is not None:
                total, count = errors[name]
                errors[name] = (total + float(point.error), count + 1)
    parts = []
    for path in other_models:
        other = pycolmap.Reconstruction(path)
        parts.append({other.image(image_id).name for image_id in other.reg_image_ids()})
    rows = []
    for source in manifest["sources"]:
        units = image_units(source)
        registered = sum(any(name in errors for name in unit) for unit in units)
        elsewhere = sum(
            not any(name in errors for name in unit) and any(name in part for part in parts for name in unit)
            for unit in units)
        sums = [errors[image["name"]] for image in source["images"] if image["name"] in errors]
        observations = sum(count for _total, count in sums)
        share = registered / len(units) if units else 0.0
        status = "not_aligned" if share < MIN_REGISTERED_SHARE else "partial" if share < COMPLETE_SHARE else "ok"
        rows.append({
            **{key: source.get(key) for key in ("id", "type", "projection", "path", "width", "height")},
            "images": len(units), "registered": registered, "elsewhere": elsewhere, "share": round(share, 4),
            "reprojection_error_px": round(sum(total for total, _ in sums) / observations, 4) if observations else None,
            "status": status, "adopted": status != "not_aligned",
            **({"unused": source["unused"]} if source.get("unused") else {}),
        })
    return {"version": 1, "parts": 1 + len(parts), "sources": rows}


def adopted_image_names(manifest: Mapping[str, Any], report: Mapping[str, Any]) -> set[str]:
    adopted = {row["id"] for row in report["sources"] if row["adopted"]}
    return {image["name"] for source in manifest["sources"] if source["id"] in adopted for image in source["images"]}


def messages(report: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """(text key, parameters) of every message about the recordings; the same facts for log, start page and protocol."""
    result: list[tuple[str, dict[str, Any]]] = []
    for row in report["sources"]:
        params = {"name": Path(str(row["path"])).name, "registered": row["registered"], "images": row["images"]}
        if row["status"] == "not_aligned":
            result.append(("not_aligned_elsewhere" if row["elsewhere"] else "not_aligned", {**params, "elsewhere": row["elsewhere"]}))
        elif row["status"] == "layered":
            result.append(("layered", params))
        elif row["status"] == "partial":
            result.append(("partial", params))
        if row["adopted"] and (row.get("sharpness") or {}).get("measured") is False:
            result.append(("unchecked", {"name": params["name"]}))
        if row.get("unused"):
            result.append(("unused", {"name": params["name"], **row["unused"]}))
    if report["parts"] > 1:
        result.append(("parts", {"parts": report["parts"]}))
    return result


LOG_TEXT = {
    "not_aligned": "Recording '{name}' does not fit the others: only {registered} of {images} images could be aligned. "
                   "It is NOT part of the point cloud.",
    "not_aligned_elsewhere": "Recording '{name}' does not fit the others: only {registered} of {images} images could be "
                             "aligned with them, {elsewhere} form a separate part. It is NOT part of the point cloud.",
    "partial": "Recording '{name}': only {registered} of {images} images could be aligned.",
    "layered": "Recording '{name}' creates several point layers at walls. It is NOT part of the point cloud.",
    "unchecked": "Recording '{name}' is used, but it was not checked for double point layers: too few flat surfaces.",
    "unused": "Recording '{name}': {count} files are not used, for example {example}. "
              "360 degree recordings must be MP4 or JPG.",
    "parts": "The alignment fell apart into {parts} separate parts; only the largest one is used.",
}


def print_report(report: Mapping[str, Any]) -> None:
    print("Recordings aligned: " + ", ".join(
        f"{source_label(row)} {row['registered']}/{row['images']}" for row in report["sources"]))
    for key, params in messages(report):
        print("WARNING: " + LOG_TEXT[key].format(**params))


def save_report(report_directory: Path, report: Mapping[str, Any]) -> None:
    report_directory.mkdir(parents=True, exist_ok=True)
    (report_directory / REPORT_NAME).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def load_report(project_directory: Path, *, unpublished: bool = False) -> dict[str, Any] | None:
    """The report of the valid model, or of a new alignment that runs or failed before it replaced that model."""
    from samcloud.engine.alignment_switch import STAGING

    folder = Path(project_directory) / "products" / STAGING if unpublished else Path(project_directory)
    try:
        value = json.loads((folder / "reports" / REPORT_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) and isinstance(value.get("sources"), list) else None


def keep_images(source_model: Path, destination_model: Path, names: set[str]) -> int:
    """Write the model with only the images in ``names`` (and the points they still see); returns the image count."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(source_model)
    drop = {reconstruction.image(image_id).frame_id for image_id in reconstruction.reg_image_ids()
            if reconstruction.image(image_id).name not in names}
    for frame_id in drop:
        reconstruction.deregister_frame(frame_id)
    destination_model.mkdir(parents=True, exist_ok=True)
    reconstruction.write(destination_model)
    return reconstruction.num_reg_images()


def fixed_rig_bundle_adjustment(input_model: Path, output_model: Path, fixed_camera_ids: set[int]) -> None:
    """Bundle adjustment in which the calibrated 360 cameras and their rig stay fixed and the normal cameras are free."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(input_model)
    config = pycolmap.BundleAdjustmentConfig()
    for image_id in reconstruction.reg_image_ids():
        config.add_image(image_id)
    for camera_id in fixed_camera_ids & set(reconstruction.cameras):
        config.set_constant_cam_intrinsics(camera_id)
    config.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    options = pycolmap.BundleAdjustmentOptions(
        refine_focal_length=True, refine_principal_point=True, refine_extra_params=True, refine_sensor_from_rig=False)
    pycolmap.create_default_bundle_adjuster(options, config, reconstruction).solve()
    reconstruction.update_point_3d_errors()
    output_model.mkdir(parents=True, exist_ok=True)
    reconstruction.write(output_model)


# ------------------------------------------------------------------------------------- surface sharpness


def surface_patches(points: np.ndarray, normals: np.ndarray, patch: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """(centre, normal) of flat pieces of the cloud: cells of ``patch`` size whose normals mostly agree."""
    cells = np.floor(points / patch).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse.reshape(-1), kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)])
    usable = np.flatnonzero(counts >= 200)
    if len(usable) > MAX_PATCHES:
        usable = usable[np.linspace(0, len(usable) - 1, MAX_PATCHES, dtype=int)]
    result = []
    for cell in usable:
        rows = order[starts[cell]:starts[cell + 1]]
        cell_normals = normals[rows]
        # dominant direction, sign free (both faces of a thin wall)
        _values, vectors = np.linalg.eigh(cell_normals.T @ cell_normals)
        normal = vectors[:, -1]
        agree = np.abs(cell_normals @ normal) > 0.94  # 20 degrees
        if agree.mean() < 0.6:
            continue
        distances = points[rows][agree] @ normal
        histogram, edges = np.histogram(distances, bins=max(8, int(np.ptp(distances) / (0.02 * patch)) + 1))
        peak = int(np.argmax(histogram))
        near = agree.nonzero()[0][np.abs(distances - 0.5 * (edges[peak] + edges[peak + 1])) < 0.04 * patch]
        if len(near) < 100:
            continue
        flat = points[rows][near]
        centre = flat.mean(axis=0)
        _u, _s, axes = np.linalg.svd(flat - centre, full_matrices=False)
        result.append((centre, axes[-1]))
    return result


def surface_sharpness(points: np.ndarray, patches: Sequence[tuple[np.ndarray, np.ndarray]], patch: float,
                      units_per_metre: float) -> dict[str, float]:
    """Layer measures of the benchmark's wall check (``faces_multilayer_share``, ``wall_offlayer_share``, spread) on
    free patches: no floor plan or classes exist right after the dense fusion."""
    from scipy.spatial import cKDTree

    from samcloud.bench.metrics_wall_sharpness import DEFAULT_PARAMS, analyse_distances

    window = float(DEFAULT_PARAMS["window_m"]) * units_per_metre
    radius = 0.5 * patch
    tree = cKDTree(points)
    layers, spreads, off, total = [], [], 0, 0
    for centre, normal in patches:
        rows = tree.query_ball_point(centre, math.hypot(radius, window))
        relative = points[rows] - centre
        signed = relative @ normal
        lateral = np.linalg.norm(relative - signed[:, None] * normal, axis=1)
        signed = signed[(np.abs(signed) <= window) & (lateral <= radius)]
        if len(signed) < 100:
            layers.append(np.nan)
            continue
        result = analyse_distances(signed / units_per_metre, DEFAULT_PARAMS)
        layers.append(result["layers"])
        spreads.append(result["spread_m"])
        off += int(result["off_mask"].sum())
        total += len(signed)
    measured = np.asarray([value for value in layers if np.isfinite(value)])
    return {
        "patches": int(len(measured)),
        "multilayer_share": round(float(np.mean(measured >= 2)), 4) if len(measured) else 0.0,
        "offlayer_share": round(off / total, 4) if total else 0.0,
        "spread_p50_m": round(float(np.median(spreads)), 4) if spreads else 0.0,
    }


def compare_sharpness(before_ply: Path, after_ply: Path, units_per_metre: float) -> dict[str, Any]:
    """Sharpness without (``before``) and with a recording (``after``) on the same patches; ``layered`` is the verdict.

    The tolerances are those of the wall sharpness benchmark. Too few flat patches -> ``measured`` False.
    """
    from samcloud.bench.metrics_wall_sharpness import SPECS

    tolerance = {spec.name: spec.tolerance for spec in SPECS}
    before, normals = _read_cloud(before_ply)
    after, _ = _read_cloud(after_ply)
    patch = PATCH_M * units_per_metre
    patches = surface_patches(before, normals, patch)
    if len(patches) < MIN_PATCHES:
        return {"measured": False, "layered": False, "patches": len(patches)}
    first = surface_sharpness(before, patches, patch, units_per_metre)
    second = surface_sharpness(after, patches, patch, units_per_metre)
    extra = second["multilayer_share"] - first["multilayer_share"]
    wider = second["spread_p50_m"] - first["spread_p50_m"]
    layered = (
        extra > tolerance["faces_multilayer_share"] and round(extra * len(patches)) >= MIN_EXTRA_LAYERED
        # more points beside the wall only count when the walls got wider too: denser clouds alone show more of them
        or second["offlayer_share"] - first["offlayer_share"] > tolerance["wall_offlayer_share"]
        and wider > tolerance["wall_spread_p50_m"]
        or wider > MAX_WIDER_M)
    return {"measured": True, "layered": bool(layered), "without": first, "with": second,
            "units_per_metre": units_per_metre}


def _read_cloud(path: Path, limit: int = 6_000_000) -> tuple[np.ndarray, np.ndarray]:
    from samcloud.engine.ply_io import read_vertex_array

    vertices = read_vertex_array(path)
    step = max(1, math.ceil(len(vertices) / limit))
    vertices = vertices[::step]
    return (np.column_stack([vertices[axis] for axis in ("x", "y", "z")]).astype(float),
            np.column_stack([vertices[axis] for axis in ("nx", "ny", "nz")]).astype(float))


def check_layers(
    manifest: Mapping[str, Any], report: dict[str, Any], units_per_metre: float,
    fuse: Callable[[set[str], str], Path],
) -> Path | None:
    """Add the adopted recordings one after the other to the largest one and reject those that create point layers.

    ``fuse(image names, label)`` fuses the depth maps of these images and returns the cloud. Updates ``report``.
    Returns the last accepted cloud, None when there was nothing to compare.
    """
    names = {source["id"]: {image["name"] for image in source["images"]} for source in manifest["sources"]}
    rows = sorted((row for row in report["sources"] if row["adopted"]), key=lambda row: -len(names[row["id"]]))
    if len(rows) < 2:
        return None
    accepted = names[rows[0]["id"]]
    cloud = fuse(accepted, rows[0]["id"])
    for row in rows[1:]:
        candidate = fuse(accepted | names[row["id"]], row["id"])
        row["sharpness"] = result = compare_sharpness(cloud, candidate, units_per_metre)
        if result["layered"]:
            row.update(status="layered", adopted=False)
        else:
            accepted = accepted | names[row["id"]]
            cloud = candidate
    return cloud
