# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Stage a SAMcloud project as a COLMAP text scene for PERF-GS (experiment): ``products/splat/scene``.

``python -m samcloud.tools.splat_staging PROJECT [--exclude-face left] [--offset X Y Z] [--seed-points N]``

Reads the project, writes only below ``products/splat``. Image names keep their face folder
(``front/panorama_000000.jpg``), because the base names repeat in every face.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from samcloud.core.sparse_model import resolve_sparse_model
from samcloud.engine.ply_io import read_vertex_array

SEED_POINTS = 500_000
SEED_VOXEL_M = 0.03


def shift_pose(rotation: np.ndarray, translation: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Translation of the same camera after ``offset`` is subtracted from the world: t = -R (C - offset)."""
    centre = -rotation.T @ translation
    return -rotation @ (centre - offset)


def voxel_subsample(xyz: np.ndarray, target: int, voxel: float = SEED_VOXEL_M) -> tuple[np.ndarray, float]:
    """Sorted indices of the first point per voxel; the voxel grows until at most ``target`` points remain."""
    if target < 1:
        raise ValueError("the number of seed points must be positive")
    if len(xyz) <= target:
        return np.arange(len(xyz)), 0.0
    low = xyz.min(axis=0)
    while True:
        cell = np.floor((xyz - low) / voxel).astype(np.int64)
        if cell.max() >= 1 << 21:
            raise ValueError("the cloud is too large for the seed voxel size")
        _, index = np.unique((cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2], return_index=True)
        if len(index) <= target:
            return np.sort(index), voxel
        voxel *= max(1.02, (len(index) / target) ** 0.5)  # surfaces: count ~ 1 / voxel^2


def write_scene(sparse_dir: Path, cameras: list[tuple], images: list[tuple], xyz: np.ndarray, rgb: np.ndarray,
                offset: np.ndarray) -> None:
    """Write cameras (id, model, w, h, params), images (id, qvec wxyz, R, t, camera id, name) and points, shifted."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    with (sparse_dir / "cameras.txt").open("w", encoding="utf-8", newline="\n") as file:
        for camera_id, model, width, height, params in cameras:
            file.write(f"{camera_id} {model} {width} {height} {' '.join(repr(float(p)) for p in params)}\n")
    with (sparse_dir / "images.txt").open("w", encoding="utf-8", newline="\n") as file:
        for image_id, qvec, rotation, translation, camera_id, name in images:
            pose = [*qvec, *shift_pose(rotation, translation, offset)]
            file.write(f"{image_id} {' '.join(repr(float(p)) for p in pose)} {camera_id} {name}\n")
            # PERF-GS drops blank lines before pairing: an empty observation line would lose every second image.
            file.write("0 0 -1\n")
    with (sparse_dir / "points3D.txt").open("w", encoding="utf-8", newline="\n") as file:
        for index, (point, colour) in enumerate(zip(np.asarray(xyz, np.float64) - offset, rgb), start=1):
            file.write(f"{index} {point[0]:.6f} {point[1]:.6f} {point[2]:.6f} {colour[0]} {colour[1]} {colour[2]} 0\n")


def _camera_table(reconstruction) -> list[tuple]:
    return [(i, c.model.name, c.width, c.height, [float(p) for p in c.params])
            for i, c in sorted(reconstruction.cameras.items())]


def _image_folder(project: Path, dense_cameras: list[tuple]) -> Path:
    """Undistorted images, or the 360 cube faces when undistortion changed nothing (identical pinhole cameras)."""
    import pycolmap

    undistorted = project / "products" / "dense" / "images"
    if undistorted.is_dir():
        return undistorted
    cubemap = project / "inputs" / "cubemap"
    model = resolve_sparse_model(project / "products" / "sparse")
    if cubemap.is_dir() and model is not None and _camera_table(pycolmap.Reconstruction(model)) == dense_cameras:
        return cubemap
    raise FileNotFoundError(f"No undistorted images for {project}; run COLMAP image_undistorter first")


def stage_project(project: Path, *, exclude_faces: tuple[str, ...] = (), offset=(0.0, 0.0, 0.0),
                  seed_points: int = SEED_POINTS) -> dict:
    """Build the scene once; ``splat_meta.json`` is written last and marks it as complete."""
    import pycolmap
    from PIL import Image

    started = time.perf_counter()
    project = Path(project).resolve()
    if not (project / "project.samcloud.yml").is_file():
        raise FileNotFoundError(f"Not a SAMcloud project: {project}")
    scene = project / "products" / "splat" / "scene"
    meta_path = scene.parent / "splat_meta.json"
    options = {"exclude_faces": sorted(exclude_faces), "offset": [float(v) for v in offset], "seed_points": seed_points}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["options"] != options:
            raise ValueError(f"{scene} was staged with other options: {meta['options']}")
        return meta

    model = pycolmap.Reconstruction(project / "products" / "dense" / "sparse")
    cameras = _camera_table(model)
    if any(camera[1] not in ("PINHOLE", "SIMPLE_PINHOLE") for camera in cameras):
        raise ValueError("The dense model is not a pinhole model")
    source = _image_folder(project, cameras)
    shift = np.asarray(offset, np.float64)
    images, sizes = [], {camera[0]: (camera[2], camera[3]) for camera in cameras}
    for image in sorted(model.images.values(), key=lambda item: item.name):
        if image.name.split("/")[0] in exclude_faces:
            continue
        if any(character.isspace() for character in image.name):
            raise ValueError(f"PERF-GS cannot read image names with spaces: {image.name}")
        with Image.open(source / image.name) as opened:
            if opened.size != sizes[image.camera_id]:
                raise ValueError(f"{image.name} is {opened.size}, its camera {sizes[image.camera_id]}")
        pose = image.cam_from_world()
        x, y, z, w = pose.rotation.quat
        images.append((image.image_id, (w, x, y, z), pose.rotation.matrix(), np.asarray(pose.translation),
                       image.camera_id, image.name))
    if not images:
        raise ValueError("No images left to stage")
    centres = np.array([-r.T @ t for _, _, r, t, _, _ in images]) - shift
    if np.abs(centres).max() > 1000:
        raise ValueError(f"Cameras are {np.abs(centres).max():.0f} m from the origin; pass --offset (float32 training)")

    seed: dict = {"source": "sparse"}
    if model.num_points3D():
        points = [model.points3D[key] for key in sorted(model.points3D)]
        xyz, rgb = np.array([p.xyz for p in points]), np.array([p.color for p in points])
    else:  # PERF-GS cannot start from zero points (its stereo seeding needs some, and the bounds would be empty)
        vertex = read_vertex_array(project / "products" / "dense" / "fused.ply")
        xyz = np.stack([vertex[k] for k in ("x", "y", "z")], axis=1)
        index, voxel = voxel_subsample(xyz, seed_points)
        xyz, rgb = xyz[index], np.stack([vertex[k][index] for k in ("red", "green", "blue")], axis=1)
        seed = {"source": "products/dense/fused.ply", "cloud_points": len(vertex), "voxel_m": voxel}

    linked = 0
    for item in images:
        target = scene / "images" / item[5]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            continue
        try:  # PERF-GS only ever reads the images, so a hard link is safe
            os.link(source / item[5], target)
            linked += 1
        except OSError:
            shutil.copy2(source / item[5], target)
    write_scene(scene / "sparse" / "0", cameras, images, xyz, rgb, shift)
    meta = {"options": options, "offset": options["offset"], "offset_rule": "project = splat + offset",
            "image_source": str(source), "images": len(images), "hard_linked": linked, "cameras": len(cameras),
            "image_size": list(sizes[images[0][4]]), "initial_points": len(xyz), "seed": seed,
            "staging_seconds": round(time.perf_counter() - started, 2)}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", type=Path)
    parser.add_argument("--exclude-face", action="append", default=[], help="face folder to leave out, e.g. left")
    parser.add_argument("--offset", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"))
    parser.add_argument("--seed-points", type=int, default=SEED_POINTS, help="only used without sparse points")
    args = parser.parse_args()
    print(json.dumps(stage_project(args.project, exclude_faces=tuple(args.exclude_face), offset=args.offset,
                                   seed_points=args.seed_points), indent=2))


if __name__ == "__main__":
    main()
