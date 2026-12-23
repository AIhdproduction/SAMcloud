# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Write the dense workspace files that classification and step 6 read."""

from pathlib import Path

import numpy as np

from .points import PointCloud

_VIS_POINTS = 4_000_000


def write_sparse(dense: Path, images: list[dict]) -> None:
    """Write sparse/ and sparse_txt/. Image ``i`` gets id ``i + 1``: this list order is the index used in .vis."""
    import pycolmap

    from samcloud.engine.classify import mvs_image_order

    model = pycolmap.Reconstruction()
    cameras = {}
    for number, image in enumerate(images, start=1):
        key = (image["size"], image["focal"])
        if key not in cameras:
            cameras[key] = len(cameras) + 1
            size, focal = key
            model.add_camera_with_trivial_rig(pycolmap.Camera(
                camera_id=cameras[key], model="PINHOLE", width=size, height=size,
                params=[focal, focal, size / 2, size / 2]))
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(image["rotation"]), image["translation"])
        model.add_image_with_trivial_frame(
            pycolmap.Image(image_id=number, name=image["name"], camera_id=cameras[key]), pose)
    for folder, write in (("sparse", model.write_binary), ("sparse_txt", model.write_text)):
        (dense / folder).mkdir()
        write(str(dense / folder))
    if mvs_image_order(dense / "sparse") != list(range(1, len(images) + 1)):
        raise RuntimeError("The sparse model does not keep the image order of fused.ply.vis")


def write_photo_cloud(dense: Path, cloud: PointCloud) -> None:
    """fused.ply, with intensity and station of the same points beside it."""
    vertex = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)])
    with open(dense / "fused.ply", "wb") as handle:
        handle.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(cloud)}\n"
                      + "".join(f"property float {name}\n" for name in "xyz")
                      + "".join(f"property uchar {name}\n" for name in ("red", "green", "blue"))
                      + "end_header\n").encode("ascii"))
        for part in cloud.chunks():
            data = np.empty(part.stop - part.start, vertex)
            data["xyz"], data["rgb"] = cloud.xyz[part], cloud.rgb[part]
            data.tofile(handle)
    np.save(dense / "scan_intensity.npy", cloud.intensity)
    np.save(dense / "scan_station.npy", cloud.station)


def write_visibility(path: Path, observations: list[dict], count: int) -> dict:
    """Merge the per-panorama results (sorted by point) into COLMAP's fused.ply.vis."""
    sources = [(np.load(item["points"], mmap_mode="r"), np.load(item["views"], mmap_mode="r"), item["first_image"])
               for item in observations]
    unseen = total = 0
    with open(path, "wb") as handle:
        np.array([count], "<u8").tofile(handle)
        for start in range(0, count, _VIS_POINTS):
            stop = min(count, start + _VIS_POINTS)
            points, images = [np.empty(0, np.int64)], [np.empty(0, np.uint32)]
            for rows, views, first in sources:
                low, high = np.searchsorted(rows, [np.uint32(start), np.uint32(stop - 1)], side="left")
                high += np.searchsorted(rows[high:], np.uint32(stop - 1), side="right")
                points.append(np.asarray(rows[low:high], np.int64) - start)
                images.append(np.asarray(views[low:high], np.uint32) + np.uint32(first))
            points, images = np.concatenate(points), np.concatenate(images)
            order = np.argsort(points, kind="stable")  # sources are in image order, so each list ascends
            seen = np.bincount(points, minlength=stop - start)
            stream = np.empty(stop - start + len(points), "<u4")
            heads = np.arange(stop - start) + np.append(0, np.cumsum(seen)[:-1])
            body = np.ones(len(stream), bool)
            body[heads] = False
            stream[heads], stream[body] = seen, images[order]
            stream.tofile(handle)
            unseen += int((seen == 0).sum())
            total += len(points)
    return {"unseen_points": unseen, "observations": total}
