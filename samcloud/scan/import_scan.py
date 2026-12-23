# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Turn E57 scans into the dense workspace the pipeline continues with (``--resume-classification``)::

    python -m samcloud.scan.import_scan --project projects/house --scene indoor scan_1.e57 [scan_2.e57 ...]

Everything is built in ``products/dense.importing``. Renaming it to ``products/dense`` is the last step, so an
interrupted import never looks finished; the next run starts over. If only the renaming failed, it just renames.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import contextmanager
from functools import wraps
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

from .cameras import Camera, Pose
from .e57_reader import E57Reader
from .inspector import _read_headers, inspect_files, write_inspection
from .stations import cluster_stations, image_timestamp
from .points import PointCloud, write_points
from .thinning import coarser_grid, count_reading, describe_part, merge_parts, point_count, read_scan, snap_grid
from .views import CAMERA_KINDS, VIEW_PLANS, image_covers, pad_image, plan_views, render_view, shrink_mask
from .visibility import observe
from .workspace import write_photo_cloud, write_sparse, write_visibility

SCENES = ("indoor", "outdoor")
GRIDS = {"indoor": .005, "outdoor": .01}  # metres
SLAM_RANGE = {"indoor": 20., "outdoor": 40.}  # metres
MEMORY_SHARE = .75  # of the installed RAM that classification may use for its per-point arrays
STATIONS_PER_POINT = 6  # assumed for the memory estimate; the report holds the measured value
WORKERS = max(1, min(14, (os.cpu_count() or 2) // 2))
MARKER = "scan_import_unfinished"
PUBLISH_WAIT = 600  # seconds to wait for other programs that still read the new files
# Written to scan_views.json: which files (relative to products/dense) later steps need for an image. The storage
# clean-up may only drop what none of the steps still to come lists here.
USED_BY = {
    "viewer": ["image", "sparse_txt"],
    "ai_review": ["image", "depth_map", "sparse"],
    "step_6": ["image", "depth_map", "sparse", "fused.ply", "fused.ply.vis"],
    "scan_classification": ["image", "scan"],
}


def bytes_per_point(scene: str, views_per_point: float) -> float:
    """RAM of ``classify.py`` per point: vote arrays (one float per class and fine term) plus visibility lists."""
    from samcloud.classification.custom import upgrade_classes_config
    from samcloud.engine.classify import clothing_protection_queries, mirror_queries, suppression_queries
    from samcloud.engine.fine_terms import build_fine_vocabulary

    path = Path(__file__).resolve().parents[2] / "config" / "classes.json"
    config = upgrade_classes_config(json.loads(path.read_text(encoding="utf-8")))
    internal = [suppression_queries(config, scene), mirror_queries(config, scene), clothing_protection_queries(scene)]
    queries = len(config[scene]) + sum(len(names) for names, _ in internal)
    prompts = [*config["prompts"][scene], *(prompt for names, texts in internal for prompt in (texts or names))]
    vocabulary = build_fine_vocabulary(config, scene, prompts)
    fine = vocabulary.size if vocabulary is not None else 0
    arrays = 4 * queries + 4 * fine + len(config[scene]) + 13 + 15  # scores, fine scores, winner views, counters, cloud
    resolve = queries + 16  # temporary masks and indices while the classes are resolved
    lists = 172 + 31 + 16.5 * views_per_point  # Python objects, measured with read_vis_file and the image index
    return arrays + resolve + lists


def point_limit(scenes, plan: str) -> int:
    """How many points this PC can classify."""
    import psutil

    overlap = {"cubemap": 1., "rings": 3.6}[plan]
    need = max(bytes_per_point(scene, STATIONS_PER_POINT * overlap) for scene in scenes)
    return int(MEMORY_SHARE * psutil.virtual_memory().total / need)


def _scene_list(scene, count: int) -> list[str]:
    if isinstance(scene, str):
        result = [scene] * count
    else:
        unknown = set(scene) - {"default", *map(str, range(count))}
        if unknown:
            raise ValueError(f"Scenes given for unknown stations: {', '.join(sorted(unknown))}")
        result = [scene.get(str(index), scene.get("default")) for index in range(count)]
    if any(value not in SCENES for value in result):
        raise ValueError("Every station needs the scene 'indoor' or 'outdoor' (or give a 'default')")
    return result


def _unique_names(stations: list[dict]) -> None:
    """Choices per station refer to names: add the file, then the station number, where several share one."""
    for suffix in (lambda station: Path(station["file"]).stem, lambda station: f"no. {station['index'] + 1}"):
        count = Counter(station["name"] for station in stations)
        for station in stations:
            if count[station["name"]] > 1:
                station["name"] += f" ({suffix(station)})"


def _collect(inspection: dict, selected, warnings: list) -> tuple[list[dict], list[dict], list[dict]]:
    """Stations, scans and usable panoramas over all files. ``selected`` limits a static import to some stations."""
    slam = inspection["mode"] == "slam"
    stations, scans, images = [], [], []
    offset = 0
    for file in inspection["files"]:
        with E57Reader(file["file"]) as reader:
            headers, pictures, _ = _read_headers(reader)
        for header, station in zip(headers, file["stations"]):
            number = offset + header["index"]
            if not slam:
                stations.append({"index": number, "name": station["name"], "label": station["label"],
                                 "file": file["file"], "scan": header["index"], "scanner_position": station["position"], "images": 0})
            if header["pose_status"] == "invalid" or not header["record_count"]:
                warnings.append({"code": "scan_skipped", "file": file["file"], "scan": header["index"],
                                 "detail": "invalid pose" if header["record_count"] else "no points"})
            elif selected is None or number in selected:
                scans.append({"file": file["file"], "scan": header["index"], "number": number,
                              "records": header["record_count"],
                              "positioned": header["pose_status"] == "valid",
                              "station": None if slam else number})
        for picture in pictures:
            if not picture["usable"]:
                continue
            meta = picture["metadata"]
            kind = next((kind for kind in CAMERA_KINDS if kind in meta), "")
            try:
                camera = Camera(kind, meta.get(kind))
                plan_views(camera)
            except ValueError as error:
                warnings.append({"code": "image_not_supported", "file": file["file"], "image": picture["index"],
                                 "detail": str(error)})
                continue
            pose, station = Pose.from_dict(meta["pose"]), None
            if not slam:
                station = None if picture["scan_index"] is None else offset + picture["scan_index"]
                if station is None:  # no link in the file: the scanner stood at most a metre from its camera
                    distance = [np.linalg.norm(np.subtract(s["scanner_position"], pose.translation))
                                if s["scanner_position"] else np.inf for s in stations]
                    station = int(np.argmin(distance)) if min(distance, default=np.inf) <= 1 else None
                if station is None:
                    warnings.append({"code": "image_without_station", "file": file["file"], "image": picture["index"]})
                    continue
                if selected is not None and station not in selected:
                    continue
            images.append({"file": file["file"], "image": picture["index"], "source": meta.get("name", ""),
                           "pose": pose, "camera": camera,
                           "station": station, "time": image_timestamp(meta)})
        offset += len(headers)
    if not images or not scans:
        raise ValueError("The scan contains no usable images or no points")
    if slam:
        # One trajectory per file: time stamps of different recordings must not interleave.
        for file in inspection["files"]:
            own = [image for image in images if image["file"] == file["file"]]
            membership = cluster_stations([i["pose"].translation for i in own], [i["time"] for i in own])
            first = len(stations)
            for image, member in zip(own, membership):
                image["station"] = first + int(member)
            for member in range(membership.max(initial=-1) + 1):
                mean = np.mean([i["pose"].translation for i, m in zip(own, membership) if m == member], axis=0)
                stations.append({"index": first + member, "name": f"{Path(file['file']).stem} {member + 1}",
                                 "file": file["file"], "scan": None, "scanner_position": None,
                                 "camera_position": mean.tolist(), "images": 0})
    for image in images:
        stations[image["station"]]["images"] += 1
    if len(stations) >= 1 << 16:
        raise ValueError("Too many stations")
    _unique_names(stations)
    return stations, scans, images


def _process_image(task: dict) -> dict:
    """One panorama: write its views, mask and depths, return the files with its visible points."""
    from samcloud.colmap.plane_fill import write_colmap_array

    cv2.setNumThreads(1)
    dense, camera, views = Path(task["dense"]), task["camera"], task["views"]
    with E57Reader(task["file"]) as reader:
        picture = pad_image(reader.read_image(task["image"]), camera)
        mask = reader.read_mask(task["image"])
    mask = None if mask is None else shrink_mask(mask, camera)
    for view, name in zip(views, task["names"]):
        ok, encoded = cv2.imencode(".jpg", render_view(picture, camera, view), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError(f"Could not encode {name}")
        (dense / "images" / name).write_bytes(encoded.tobytes())
    del picture
    if mask is not None:
        (dense / task["mask"]).write_bytes(cv2.imencode(".png", mask)[1].tobytes())
    points, numbers, cube, front = observe(
        PointCloud(task["cloud"]), task["rotation"], task["centre"], lambda xyz: image_covers(camera, mask, xyz), views,
        max_range=task["max_range"], photo_cloud=task["photo_cloud"] and PointCloud(task["photo_cloud"]))
    cube.save(dense / task["depth_cube"])
    for view, name in zip(views, task["names"]):
        write_colmap_array(dense / "stereo" / "depth_maps" / f"{name}.geometric.bin", cube.depth_map(view, front))
    base = Path(task["temporary"]) / f"seen_{task['number']:05d}"
    np.save(f"{base}_points.npy", points)
    np.save(f"{base}_views.npy", numbers)
    return {"points": f"{base}_points.npy", "views": f"{base}_views.npy", "first_image": task["first_image"],
            "mask": mask is not None}


def vertical_check(cloud: PointCloud, cameras: np.ndarray) -> dict:
    """Is z up? Looks for a level floor at a similar height below the cameras."""
    tilts, heights, rng = [], [], np.random.default_rng(0)
    chosen = cameras[np.unique(np.linspace(0, len(cameras) - 1, min(len(cameras), 40)).astype(int))]
    for centre in chosen:
        parts = []
        for part in cloud.chunks(centre, 3.5):
            xyz = cloud.xyz[part] - centre
            flat = np.hypot(xyz[:, 0], xyz[:, 1])
            parts.append(xyz[(xyz[:, 2] < -.3) & (flat < 3) & (flat < -1.2 * xyz[:, 2])])
        points = np.concatenate(parts).astype(np.float64) if parts else np.empty((0, 3))
        if len(points) < 50:
            continue
        points = points[rng.permutation(len(points))[:5000]]
        corners = points[rng.integers(len(points), size=(3, 200))]  # RANSAC: furniture and stairs are in the way too
        normals = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        near = np.abs(points @ normals.T - (corners[0] * normals).sum(axis=1)) < .02
        near = near[:, near.sum(axis=0).argmax()]
        middle = points[near].mean(axis=0)
        normal = np.linalg.svd(points[near] - middle, full_matrices=False)[2][-1]
        tilts.append(float(np.degrees(np.arccos(min(1., abs(normal[2]))))))
        heights.append(float(abs(middle @ normal)))
    if not tilts:
        return {"z_is_up": None, "cameras_with_floor": 0}
    tilt, height = float(np.median(tilts)), float(np.median(heights))
    scatter = float(np.median(np.abs(np.array(heights) - height)))
    return {"z_is_up": tilt < 5 and .3 < height < 3 and scatter < .4 and len(tilts) >= len(chosen) / 2,
            "cameras_with_floor": len(tilts), "cameras_checked": len(chosen), "floor_tilt_deg": round(tilt, 2),
            "camera_height_m": round(height, 2), "camera_height_scatter_m": round(scatter, 2)}


def _detect_crs(text: str, position: np.ndarray, warnings: list) -> str:
    if "LV95" in text or '"EPSG","2056"' in text:
        return "EPSG:2056"
    if text:
        warnings.append({"code": "unsupported_coordinate_system", "detail": text[:200]})
    elif 2_480_000 < position[0] < 2_840_000 and 1_070_000 < position[1] < 1_300_000:
        warnings.append({"code": "coordinate_system_assumed", "detail": "EPSG:2056 from the size of the coordinates"})
        return "EPSG:2056"
    return "LOCAL"


@contextmanager
def _worker_pool(workers: int, counter=None):
    """Worker processes with one numerics thread each. ``counter``, if given, collects the points they have read."""
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    before = {name: os.environ.get(name) for name in names}
    os.environ.update({name: "1" for name in names})
    try:
        with ProcessPoolExecutor(workers, initializer=None if counter is None else count_reading,
                                 initargs=(counter,)) as pool:
            try:
                yield pool
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    finally:
        for name, value in before.items():
            os.environ.pop(name) if value is None else os.environ.__setitem__(name, value)


def _write_json(path: Path, value) -> None:
    from samcloud.engine.geometry.outdoor_cleanup.cli import write_text_atomic

    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def is_occupied(folder: Path) -> bool:
    """A new project already has empty product folders; only a folder with content (or a file) is in the way."""
    return folder.exists() and not (folder.is_dir() and next(folder.iterdir(), None) is None)


def _publish(source: Path, target: Path) -> None:
    """Windows refuses to rename a folder while any program has one of its files open (virus scanner, backup, ...)."""
    started = shown = time.perf_counter()
    while True:
        try:
            if target.is_dir():
                target.rmdir()  # Windows does not rename onto an existing folder; fails if it is not empty
            source.rename(target)
            return
        except PermissionError as error:
            now = time.perf_counter()
            if now - started >= PUBLISH_WAIT:
                raise PermissionError(f"The import is complete, but another program still uses its files, so {source} "
                                      f"cannot be renamed to {target.name}. Close that program and start the same "
                                      "import again: it only finishes this step.") from error
            if now - shown >= 10:
                shown = now
                print(f"[scan import] waiting for another program that uses the new files: {now - started:.0f} of "
                      f"at most {PUBLISH_WAIT} s", flush=True)
            time.sleep(1)


def _finished_import(work: Path, report: Path, request: dict) -> dict | None:
    """The report of an import of the same files with the same settings that only lacks the renaming."""
    if (work / MARKER).exists() or not (work / "fused.ply.vis").is_file():
        return None
    try:
        stored = json.loads(report.read_text(encoding="utf-8"))
        return stored if stored["request"] == json.loads(json.dumps(request)) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


@contextmanager
def project_lock(project: Path | str):
    """One import or classification per project. The system releases the lock when a process ends, also by a crash."""
    from samcloud.assistant.history import _try_lock, _unlock

    path = Path(project).absolute() / "products" / "scan_import.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b", buffering=0) as handle:
        if not _try_lock(handle):
            handle.seek(1)  # Windows does not let others read the locked first byte
            raise FileExistsError("Another scan import or classification of this project is running (process "
                                  f"{handle.read().decode(errors='replace').strip()}): {project}")
        try:
            handle.truncate(0)
            handle.write(f" {os.getpid()}\n".encode())
            yield
        finally:
            _unlock(handle)


def _locked(function):
    @wraps(function)
    def run(files, project, **options):
        with project_lock(project):
            return function(files, project, **options)
    return run


def _check_side_files(products: Path) -> None:
    """Refuse to replace files that did not come from a scan import (it writes scan_origin.json first)."""
    from samcloud.pointcloud.georeference import SCAN_TRANSLATION

    def read(name):
        try:
            value = json.loads((products / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    names = ("scan_origin.json", "scan_views.json", "georeference.json", "image_list.txt")
    foreign = [name for name in names if (products / name).exists()]
    if {"origin", "crs", "coordinate_metadata"} <= read("scan_origin.json").keys():
        foreign = [name for name in foreign
                   if name == "georeference.json" and read(name).get("method") != SCAN_TRANSLATION]
    if foreign:
        raise FileExistsError(f"Not written by a scan import, use an empty project: "
                              f"{', '.join(str(products / name) for name in foreign)}")


@_locked
def import_scan(files, project: Path | str, *, scene="indoor", mode: str = "auto", view_plan: str = "cubemap",
                grids: dict[str, float] | None = None, max_points: int | None = None, stations=None,
                workers: int = WORKERS, progress=lambda share, detail: None) -> dict:
    """Build ``<project>/products/dense`` and return the import report.

    ``scene`` is one value or a mapping of station numbers (as text; ``default`` for the rest). ``max_points``
    replaces the limit derived from the RAM. ``stations`` restricts a static import to these station numbers.
    ``progress`` gets the finished share (0 to 1) and an English text such as "Panorama 12/71".
    """
    if view_plan not in VIEW_PLANS:
        raise ValueError(f"Unknown view plan: {view_plan}")
    if max_points is not None and max_points < 1:
        raise ValueError("The point limit must be positive")
    wanted = {**GRIDS, **(grids or {})}
    from samcloud.pointcloud.georeference import scan_georeference

    started, timings, warnings = time.perf_counter(), {}, []
    project = Path(project).absolute()
    products = project / "products"
    dense, work = products / "dense", products / "dense.importing"
    if is_occupied(dense):
        raise FileExistsError(f"The project already has a dense workspace: {dense}")
    _check_side_files(products)
    report_path = project / "reports" / "scan_import_report.json"
    sources = [Path(path).absolute() for path in files]
    request = {"files": [[str(path), path.stat().st_size, path.stat().st_mtime_ns] for path in sources if path.is_file()],
               "scene": scene if isinstance(scene, str) else {str(key): value for key, value in scene.items()},
               "mode": mode, "view_plan": view_plan, "grids": wanted, "max_points": max_points,
               "stations": None if stations is None else sorted(stations)}
    if work.exists():
        report = _finished_import(work, report_path, request)
        if report:
            print("[scan import] an earlier run finished everything but the last renaming", flush=True)
            _publish(work, dense)
            return report
        # the marker is gone if only the last rename failed
        if any(work.iterdir()) and not ((work / MARKER).is_file() or (work / "scan" / "points").is_dir()):
            raise FileExistsError(f"Not an unfinished scan import: {work}")
        shutil.rmtree(work)

    def finished(stage):
        timings[stage] = round(time.perf_counter() - started - sum(timings.values()), 1)
        print(f"[scan import] {stage}: {timings[stage]:.0f} s", flush=True)

    inspection = inspect_files(files, mode)
    write_inspection(project, inspection)
    if not inspection["importable"]:
        raise ValueError("The scan cannot be imported: " + ", ".join(
            f"{error['code']} ({Path(error['file']).name})" if "file" in error else error["code"]
            for error in inspection["errors"]))
    warnings.extend(w for w in inspection["warnings"] if w["code"] != "stations_without_image")
    slam = inspection["mode"] == "slam"
    station_list, scans, images = _collect(inspection, None if stations is None or slam else set(stations), warnings)
    scenes = _scene_list(scene, len(station_list))
    centres = np.array([image["pose"].translation for image in images])
    origin = np.round(np.median(centres, axis=0), -1)
    crs = _detect_crs(inspection["coordinate_metadata"], origin, warnings)
    used_scenes = sorted({scenes[i["station"]] for i in images} | {scenes[s["station"]] for s in scans if not slam})
    limit = max_points or point_limit(used_scenes, view_plan)

    temporary = work / "temporary"
    temporary.mkdir(parents=True)
    (work / MARKER).write_text("Unfinished scan import; safe to replace.\n", encoding="utf-8")
    finished("inspection")
    counter, millions = multiprocessing.Value("q", 0), sum(scan["records"] for scan in scans) / 1e6
    with _worker_pool(workers, counter) as pool:
        used = {name: snap_grid(wanted[name]) for name in used_scenes}
        shared = {"origin": origin, "folder": str(temporary), "grids": used, "scenes": np.array(scenes),
                  "cameras": {"positions": centres - origin, "stations": np.array([i["station"] for i in images])}}
        reading = [pool.submit(read_scan, {**scan, **shared}) for scan in scans]
        waiting = reading
        while waiting:
            ready, waiting = wait(waiting, timeout=1)
            read = counter.value / 1e6
            progress(.15 * min(read / millions, 1), f"Million points read {read:.0f}/{millions:.0f}")
            for future in ready:
                future.result()  # raises the error of a scan at once
        results = [future.result() for future in reading]
        counts = {key: sum(result["counts"][key] for result in results) for key in results[0]["counts"]}
        finished("reading")
        progress(.15, "Thinning the points")

        merged = {name: merge_parts(pool, [part for result in results for part in result["parts"].get(name, [])],
                                    used[name], temporary, f"merged_{name}") for name in used_scenes}
        merged = {name: parts for name, parts in merged.items() if parts}
        used = {name: used[name] for name in merged}
        if not merged:
            raise ValueError("The scan contains no valid points")
        cloud = write_points(work / "scan" / "points", list(pool.map(
            describe_part, [part for name in merged for part in merged[name]])))
        photo_grid, photo_count, attempt = dict(used), len(cloud), 0
        while photo_count > limit:  # fused.ply and fused.ply.vis only; the point store keeps the wanted grid
            attempt += 1
            cell = coarser_grid(merged, photo_grid, limit)
            for name in merged:
                if photo_grid[name] < cell:
                    merged[name] = merge_parts(pool, merged[name], cell, temporary, f"coarse_{attempt}_{name}")
                    photo_grid[name] = cell
            photo_count = sum(map(point_count, merged.values()))
        reason, photo_cloud = None, cloud
        if attempt:
            reason = (f"{len(cloud):,} points on the wanted grid exceed the limit of {limit:,} points "
                      + ("(set by hand)" if max_points else f"({MEMORY_SHARE:.0%} of the installed RAM)"))
            text = ", ".join(f"{name} {wanted[name] * 1000:g} mm -> {photo_grid[name] * 1000:.2f} mm" for name in used)
            print(f"[scan import] WARNING: GRID COARSENED for fused.ply ({text}): {reason}", flush=True)
            warnings.append({"code": "grid_coarsened", "detail": f"fused.ply, {text}: {reason}"})
            photo_cloud = write_points(temporary / "photo", list(pool.map(
                describe_part, [part for name in merged for part in merged[name]])))
        write_photo_cloud(work, photo_cloud)
        finished("thinning")

        vertical = vertical_check(cloud, centres - origin)
        if not vertical["z_is_up"]:
            warnings.append({"code": "vertical_axis_uncertain", "detail": "No level floor found below the cameras"})

        for folder in ("masks", "depth"):
            (work / "scan" / folder).mkdir()
        records, tasks, panoramas, image_table = [], [], [], {}
        for number, image in enumerate(images):
            pose, views = image["pose"], plan_views(image["camera"], view_plan)
            names = [f"{view.id}/panorama_{number:06d}.jpg" for view in views]
            tasks.append({
                "dense": str(work), "temporary": str(temporary), "cloud": str(cloud.folder), "file": image["file"],
                "photo_cloud": str(photo_cloud.folder) if attempt else None,
                "mask": f"scan/masks/panorama_{number:06d}.png", "depth_cube": f"scan/depth/panorama_{number:06d}.npy",
                "image": image["image"], "number": number, "camera": image["camera"], "views": views, "names": names,
                "first_image": len(records), "rotation": pose.rotation, "centre": pose.translation - origin,
                "max_range": SLAM_RANGE[scenes[image["station"]]] if slam else None})
            for view, name in zip(views, names):
                rotation = (pose.rotation @ view.rotation).T
                records.append({"name": name, "size": view.size, "focal": view.focal, "rotation": rotation,
                                "translation": -rotation @ (pose.translation - origin)})
                image_table[name] = {
                    "panorama": number, "station": image["station"], "view": view.id, "image": f"images/{name}",
                    "depth_map": f"stereo/depth_maps/{name}.geometric.bin"}
            panoramas.append({
                "number": number, "station": image["station"], "file": image["file"], "image": image["image"],
                "name": image["source"], "camera": {"kind": image["camera"].kind, "params": image["camera"].params},
                "rotation": pose.rotation.tolist(), "centre": (pose.translation - origin).tolist(),
                "max_range": tasks[-1]["max_range"], "images": names, "depth_cube": tasks[-1]["depth_cube"]})
        for folder in {Path(record["name"]).parent for record in records}:
            (work / "images" / folder).mkdir(parents=True)
            (work / "stereo" / "depth_maps" / folder).mkdir(parents=True)
        write_sparse(work, records)
        observations = []
        progress(.25, f"Panorama 0/{len(tasks)}")
        for result in pool.map(_process_image, tasks):
            observations.append(result)
            progress(.25 + .7 * len(observations) / len(tasks), f"Panorama {len(observations)}/{len(tasks)}")
        for entry, task, result in zip(panoramas, tasks, observations):
            entry["mask"] = task["mask"] if result["mask"] else None
        finished("images and visibility")
    kept = len(cloud)
    del cloud, photo_cloud  # Windows cannot rename or delete files that are still mapped
    seen = write_visibility(work / "fused.ply.vis", observations, photo_count)
    finished("visibility file")

    views_per_point = seen["observations"] / photo_count
    need = photo_count * max(bytes_per_point(name, views_per_point) for name in used)
    for station in station_list:
        position = station["scanner_position"] or station.get("camera_position")
        station["scene"] = scenes[station["index"]]
        station["local_position"] = None if position is None else (np.array(position) - origin).tolist()
    imported = {scan["number"] for scan in scans}
    report = {
        "request": request, "files": [str(path) for path in sources], "mode": inspection["mode"], "view_plan": view_plan,
        "stations": len(station_list) if slam else len(imported),
        "stations_without_image": [] if slam else [
            {"station": s["index"], "name": s["name"]} for s in station_list
            if not s["images"] and s["index"] in imported],
        "panoramas": len(images), "images": len(records),
        "points": {**counts, "kept": kept, "photo_cloud": photo_count, "unseen": seen["unseen_points"],
                   "unseen_share": round(seen["unseen_points"] / photo_count, 4), "views_per_point": round(views_per_point, 2)},
        "grid": {"wanted_m": {name: wanted[name] for name in used}, "used_m": used,
                 "photo_cloud_m": photo_grid, "photo_cloud_coarsened": bool(attempt),
                 "reason": reason, "photo_cloud_limit": limit},
        "classification_memory_gb": round(need / 1e9, 1), "vertical": vertical, "crs": crs, "origin": origin.tolist(),
        "warnings": warnings}
    _write_json(products / "scan_origin.json", {
        "origin": origin.tolist(), "crs": crs, "coordinate_metadata": inspection["coordinate_metadata"]})
    _write_json(products / "scan_views.json", {
        "view_plan": view_plan, "mode": inspection["mode"], "stations": station_list,
        "panoramas": panoramas, "images": image_table, "used_by": USED_BY})
    _write_json(products / "georeference.json", scan_georeference(origin, crs, len(images)))
    (products / "image_list.txt").write_text(
        "".join(f"{record['name']}\n" for record in records), encoding="utf-8")
    shutil.rmtree(temporary)
    finished("closing")
    report["seconds"] = {**timings, "total": round(time.perf_counter() - started, 1)}
    _write_json(report_path, report)
    (work / MARKER).unlink()
    _publish(work, dense)
    print(f"[scan import] {kept:,} of {counts['read']:,} points, {len(records)} images, "
          f"{report['points']['unseen_share']:.1%} unseen, {report['seconds']['total']:.0f} s", flush=True)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="E57 files in one common coordinate system")
    parser.add_argument("--project", required=True, help="project folder; the workspace goes to products/dense")
    parser.add_argument("--scene", required=True,
                        help="indoor, outdoor or a JSON file {station number: scene, \"default\": scene}")
    parser.add_argument("--mode", choices=("auto", "static", "slam"), default="auto")
    parser.add_argument("--view-plan", choices=VIEW_PLANS, default="cubemap")
    parser.add_argument("--grid-indoor", type=float, default=GRIDS["indoor"], help="metres")
    parser.add_argument("--grid-outdoor", type=float, default=GRIDS["outdoor"], help="metres")
    parser.add_argument("--max-points", type=int, help="point limit; default: derived from the installed RAM")
    args = parser.parse_args(argv)
    try:
        scene = args.scene if args.scene in SCENES else json.loads(Path(args.scene).read_text(encoding="utf-8"))
        import_scan(args.files, args.project, scene=scene, mode=args.mode, view_plan=args.view_plan,
                    grids={"indoor": args.grid_indoor, "outdoor": args.grid_outdoor}, max_points=args.max_points)
    except (ValueError, OSError) as error:
        print(f"[scan import] ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
