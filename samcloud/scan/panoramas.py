# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read an imported scan: panoramas with their views, stations and points.

Example (visible points of one panorama, chunk by chunk)::

    scan = ScanWorkspace(project)
    for panorama in scan.panoramas:
        cube, covers = panorama.depth_cube(), panorama.covers()
        for part in scan.points.chunks(panorama.centre, panorama.max_range):
            xyz = panorama.to_image(scan.points.xyz[part])
            for view, image in zip(panorama.views, panorama.images):
                rows, pixels, depth = visible_in_view(cube, view, xyz, scan.points.spacing[part], covers,
                                                      max_range=panorama.max_range)
                # point number = part.start + rows, colour or label at floor(pixels) in scan.image_path(image)
"""

from dataclasses import dataclass, field
import json
from pathlib import Path

import cv2
import numpy as np

from .cameras import Camera
from .points import PointCloud, to_image_frame
from .views import View, image_covers, plan_views
from .visibility import DepthCube


@dataclass(frozen=True)
class Panorama:
    """One spherical or pinhole image. ``rotation`` maps the E57 image frame to local axes, ``centre`` is the camera position."""

    number: int
    station: int  # index into ScanWorkspace.stations and value of PointCloud.station
    camera: Camera
    rotation: np.ndarray = field(repr=False)
    centre: np.ndarray
    views: list[View] = field(repr=False)
    images: list[str] = field(repr=False)  # image names (as in the sparse model), parallel to views
    max_range: float | None  # metres; None = unlimited (static scans)
    depth_path: Path = field(repr=False)
    mask_path: Path | None = field(repr=False)

    def to_image(self, xyz: np.ndarray) -> np.ndarray:
        """Local points in the image frame, as ``View.project`` and ``visible_points`` expect them."""
        return to_image_frame(xyz, self.rotation, self.centre)

    def mask(self) -> np.ndarray | None:
        """imageMask of the whole panorama, nonzero = valid, one pixel smaller than in the file."""
        if self.mask_path is None:
            return None
        mask = cv2.imdecode(np.fromfile(self.mask_path, np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Unreadable image mask: {self.mask_path}")
        return mask

    def covers(self):
        """Function: image frame points -> True where the panorama has a valid picture."""
        mask = self.mask()
        return lambda xyz: image_covers(self.camera, mask, xyz)

    def depth_cube(self) -> DepthCube:
        return DepthCube.load(self.depth_path)


class ScanWorkspace:
    """The finished import of a project. ``stations`` are the entries of products/scan_views.json."""

    def __init__(self, project: Path | str):
        products = Path(project) / "products"
        self.dense = products / "dense"
        data = json.loads((products / "scan_views.json").read_text(encoding="utf-8"))
        self.mode, self.stations = data["mode"], data["stations"]
        self.origin = np.array(json.loads((products / "scan_origin.json").read_text(encoding="utf-8"))["origin"])
        self.points = PointCloud(self.dense / "scan" / "points")
        self.panoramas = []
        for entry in data["panoramas"]:
            camera = Camera(entry["camera"]["kind"], entry["camera"]["params"])
            self.panoramas.append(Panorama(
                entry["number"], entry["station"], camera, np.array(entry["rotation"]), np.array(entry["centre"]),
                plan_views(camera, data["view_plan"]), entry["images"], entry["max_range"],
                self.dense / entry["depth_cube"], self.dense / entry["mask"] if entry["mask"] else None))

    def image_path(self, name: str) -> Path:
        return self.dense / "images" / name
