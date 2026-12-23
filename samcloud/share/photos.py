# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Pixelated photos of a project share: selection, privacy copies and the camera list ``data/photos.json``.

Camera list (written by :func:`write_camera_list`; COLMAP projects fill it here, scan panoramas can fill it the same way)::

    {"version": 1,
     "cameras": [{"name": "0001",               # neutral name, never a file name or a date
                  "group": "1",                 # station or source folder
                  "kind": "drone",              # panorama | camera | phone | drone | tls | slam (label only)
                  "order": 1,                   # capture order
                  "position": [x, y, z],        # camera centre in the frame of the shared point cloud (metres, z up)
                  "rotation": [x, y, z, w],     # quaternion camera -> cloud; camera axes: x right, y down, z forward
                  "projection": "perspective",  # perspective | spherical
                  "fov": [h, v],                # degrees, principal point in the middle, no distortion; spherical: [360, 180]
                  "image": "photos/0001.jpg", "preview": "photos/0001_s.jpg"}],   # relative to data/
     "levels": {"site": [16 floats]}}           # row-major matrix GLB -> cloud per IFC level (only aligned models)

A spherical image is a 2:1 equirectangular picture: its centre looks along +z, its right half along +x, its top along -y.

Privacy: persons, screens and licence plates are pixelated. A picture is built from exactly the pixels its masks were
computed from (stored pixels, checked by content hash), checked after the pixelation and re-encoded without any metadata.
Whatever fails is left out (never the original); :func:`export.scan_package` rejects photos that are not in the list or
carry metadata. Pictures stored sideways are turned upright together with their camera axes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np
from PIL import Image

from samcloud.acquisition.panorama import CUBEMAP_FACE_NAMES
from samcloud.core.images import read_stored
from samcloud.core.paths import PROJECT_ROOT
from samcloud.share import export

LOGGER = logging.getLogger(__name__)

PHOTO_TEMPLATE_DIRECTORY = Path(__file__).resolve().parent / "photo_template"
MAX_PHOTOS = 80  # images per package (every image costs seconds of segmentation); spherical images come first
PHOTO_EDGE_PX, PHOTO_PREVIEW_PX = 2048, 512
SPHERE_WIDTH_PX, SPHERE_PREVIEW_PX = 4096, 1024  # 4096 = texture limit of common phones
_KINDS = {"panorama_360": "panorama", "drone_gps": "drone"}
_PHONE_MAKERS = ("apple", "google", "samsung", "huawei", "honor", "xiaomi", "oneplus", "oppo", "vivo", "motorola", "fairphone", "nothing")
_EXIF_TURNS = {3: 2, 4: 2, 5: 3, 6: 3, 7: 1, 8: 1}  # EXIF orientation -> quarter turns counter-clockwise, never mirrored

PixelMap = tuple[np.ndarray, np.ndarray, np.ndarray]  # face index, x, y (pixel indices) of every output pixel


@dataclass(frozen=True)
class Shot:
    """One capture position: a single image, or the views (cube faces, rings) of a spherical image."""

    position: np.ndarray
    rotation: np.ndarray  # 3x3 camera -> cloud
    kind: str
    group: str
    sort_key: str
    images: tuple[Path, ...]
    cameras: tuple[Any, ...]
    face_rotations: tuple[np.ndarray, ...] = ()  # face <- rig, spherical only

    @property
    def spherical(self) -> bool:
        return len(self.images) > 1


def project_shots(project_dir: Path | str) -> list[Shot]:
    """Every registered capture position with an available source image, spherical ones first, in capture order."""
    import pycolmap

    from samcloud.core.sparse_model import resolve_sparse_model
    from samcloud.viewer import cameras, scan_stations

    directory = Path(project_dir).resolve()
    if scan_stations.is_scan(directory):
        return scan_shots(directory)
    model = resolve_sparse_model(directory / "products" / "sparse")
    if model is None:
        return []
    reconstruction = pycolmap.Reconstruction(model)
    panoramas = cameras._panorama_sources(directory)
    acquisition = export._load_project(directory).get("acquisition", {})
    capture = str(acquisition.get("type", "")) if isinstance(acquisition, dict) else ""
    cubemap = directory / "inputs" / "cubemap"
    shots: list[Shot] = []
    folders: dict[str, str] = {}
    faces_by_stem: dict[str, dict[str, Any]] = {}
    for image_id in reconstruction.reg_image_ids():
        image = reconstruction.image(image_id)
        relative = Path(image.name.replace("\\", "/"))
        if relative.parts[0] in CUBEMAP_FACE_NAMES and (relative.stem in panoramas or (cubemap / relative).is_file()):
            faces_by_stem.setdefault(relative.stem, {})[relative.parts[0]] = image
            continue
        source = cameras._camera_source(directory, image.name, {}).path
        if source is None:
            continue
        pose = image.cam_from_world().inverse()
        group = folders.setdefault(relative.parent.as_posix(), str(len(folders) + 1))
        kind = _KINDS.get(capture) or ("phone" if _is_phone(source) else "camera")
        shots.append(Shot(np.asarray(pose.translation, float), pose.rotation.matrix(), kind, group,
                          relative.as_posix(), (source,), (reconstruction.camera(image.camera_id),)))
    for stem, faces in faces_by_stem.items():
        paths = tuple(cubemap / name / Path(faces[name].name).name for name in CUBEMAP_FACE_NAMES if name in faces)
        if len(paths) != len(CUBEMAP_FACE_NAMES) or not all(path.is_file() for path in paths):
            continue
        front = faces["front"].cam_from_world()
        to_faces = [(faces[name].cam_from_world() * front.inverse()).rotation.matrix() for name in CUBEMAP_FACE_NAMES]
        shots.append(Shot(np.asarray(front.inverse().translation, float), front.inverse().rotation.matrix(), "panorama", "1", stem,
                          paths, tuple(reconstruction.camera(faces[name].camera_id) for name in CUBEMAP_FACE_NAMES), tuple(to_faces)))
    return sorted(shots, key=lambda shot: (not shot.spherical, shot.sort_key))


def scan_shots(directory: Path) -> list[Shot]:
    """One shot per image of a laser scan, spherical ones first; ``sort_key`` is the number of the panorama."""
    import pycolmap

    from samcloud.scan.panoramas import ScanWorkspace
    from samcloud.scan.views import E57_FROM_RIG

    scan = ScanWorkspace(directory)
    shots: list[Shot] = []
    camera_ids: dict[bytes, int] = {}  # equal views share one id, so the renderer computes their pixel map once
    for panorama in scan.panoramas:
        cameras = []
        for view in panorama.views:
            number = camera_ids.setdefault(np.array([*view.rotation.flat, view.fov, view.size]).tobytes(), len(camera_ids) + 1)
            cameras.append(pycolmap.Camera(camera_id=number, model="PINHOLE", width=view.size, height=view.size,
                                           params=[view.focal, view.focal, view.size / 2, view.size / 2]))
        spherical = panorama.camera.kind == "sphericalRepresentation"
        axes = E57_FROM_RIG if spherical else panorama.views[0].rotation  # E57 image frame <- x right, y down, z forward
        shots.append(Shot(panorama.centre, panorama.rotation @ axes, "tls" if scan.mode == "static" else "slam",
                          str(panorama.station + 1), f"{panorama.number:06d}", tuple(scan.image_path(name) for name in panorama.images),
                          tuple(cameras), tuple(view.rotation.T @ axes for view in panorama.views) if spherical else ()))
    return sorted(shots, key=lambda shot: (not shot.spherical, shot.sort_key))


def _exif(path: Path) -> Any:
    try:
        with Image.open(path) as image:
            return image.getexif()
    except (OSError, ValueError, SyntaxError):
        return {}


def _is_phone(path: Path) -> bool:
    return str(_exif(path).get(0x010F, "")).strip().lower().startswith(_PHONE_MAKERS)


def upright_turns(shot: Shot) -> int:
    """Quarter turns (counter-clockwise, as ``np.rot90``) that make the stored picture of ``shot`` upright.

    The pose decides: the cloud is z up. Only a camera looking steeply up or down has no upright side of its own; there
    the EXIF orientation counts.
    """
    if shot.spherical:
        return 0
    x, y = shot.rotation[2, :2]  # world up in the image plane (x right, y down)
    if np.hypot(x, y) < 0.5:
        return _EXIF_TURNS.get(_exif(shot.images[0]).get(0x0112), 0)
    up = [-y, x, y, -x]  # how far the picture points up after 0, 1, 2, 3 turns
    best = int(np.argmax(up))
    return best if up[best] - up[0] > 0.2 else 0  # held diagonally: leave it


def _turned(pixels: np.ndarray, rotation: np.ndarray, fov: list[float], turns: int) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Picture, camera axes and field of view after ``turns`` counter-clockwise quarter turns."""
    quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    axes = rotation @ np.linalg.matrix_power(quarter, turns)
    return np.ascontiguousarray(np.rot90(pixels, turns)), axes, fov[::-1] if turns % 2 else fov


def _spread(shots: list[Shot], count: int) -> list[Shot]:
    """``count`` shots spread evenly over positions and viewing directions (farthest first), in capture order."""
    if len(shots) <= count:
        return shots
    if count <= 0:
        return []
    positions = np.array([shot.position for shot in shots])
    forward = np.array([shot.rotation[:, 2] for shot in shots])
    extent = max(float(np.linalg.norm(np.ptp(positions, axis=0))), 1e-6)
    distance = np.full(len(shots), np.inf)
    chosen = [0]
    while len(chosen) < count:
        last = chosen[-1]
        step = np.linalg.norm(positions - positions[last], axis=1) / extent
        if not shots[last].spherical:  # a turn by 180 degrees counts like a third of the site
            step = step + np.arccos(np.clip(forward @ forward[last], -1, 1)) / np.pi / 3
        distance = np.minimum(distance, step)
        distance[last] = -1
        chosen.append(int(np.argmax(distance)))
    return [shots[index] for index in sorted(chosen)]


def select_shots(shots: list[Shot], limit: int = MAX_PHOTOS) -> list[Shot]:
    """At most ``limit`` shots; spherical images have priority, both kinds are thinned by distance."""
    spheres = _spread([shot for shot in shots if shot.spherical], limit)
    return spheres + _spread([shot for shot in shots if not shot.spherical], limit - len(spheres))


# ------------------------------------------------------------------------------------------------
# images
# ------------------------------------------------------------------------------------------------

def _perspective_map(camera: Any) -> tuple[PixelMap, list[float]]:
    """Undistorted, centred output pixels -> pixels of the source image; and the field of view in degrees."""
    import pycolmap

    ideal = pycolmap.undistort_camera(pycolmap.UndistortCameraOptions(), camera)
    half_x = min(ideal.principal_point_x, ideal.width - ideal.principal_point_x) / ideal.focal_length_x
    half_y = min(ideal.principal_point_y, ideal.height - ideal.principal_point_y) / ideal.focal_length_y
    scale = min(PHOTO_EDGE_PX, max(ideal.width, ideal.height)) / max(half_x, half_y)
    width, height = max(1, round(half_x * scale)), max(1, round(half_y * scale))
    x, y = np.meshgrid(((np.arange(width) + 0.5) / width * 2 - 1) * half_x, ((np.arange(height) + 0.5) / height * 2 - 1) * half_y)
    pixels = camera.img_from_cam(np.stack([x.ravel(), y.ravel(), np.ones(x.size)], axis=1)).astype(np.float32) - 0.5
    fov = [float(np.degrees(2 * np.arctan(half))) for half in (half_x, half_y)]
    return (np.zeros((height, width), np.uint8), pixels[:, 0].reshape(height, width), pixels[:, 1].reshape(height, width)), fov


def _sphere_map(shot: Shot, width: int) -> PixelMap:
    """Equirectangular output pixels -> view and pixel, with the calibration of every cube face from the bundle adjustment.

    A ray belongs to the view it hits farthest from the border, relative to the view's size (equal cube faces: the nearest one).

    The refined focal lengths differ from the ideal 90 degree faces (vertical stitching error of the 360 camera); using
    them is what makes the sphere match the model.
    """
    height = width // 2
    longitude = ((np.arange(width, dtype=np.float32) + 0.5) / width - 0.5) * 2 * np.pi
    latitude = (0.5 - (np.arange(height, dtype=np.float32) + 0.5) / height)[:, None] * np.pi
    rays = np.stack(np.broadcast_arrays(np.cos(latitude) * np.sin(longitude), -np.sin(latitude), np.cos(latitude) * np.cos(longitude)), axis=-1)
    face = np.zeros((height, width), np.uint8)
    best = np.full((height, width), np.inf, np.float32)
    map_x, map_y = np.zeros_like(best), np.zeros_like(best)
    for index, (rotation, camera) in enumerate(zip(shot.face_rotations, shot.cameras, strict=True)):
        local = rays @ rotation.T.astype(np.float32)
        half = np.array([camera.width / camera.focal_length_x, camera.height / camera.focal_length_y], np.float32) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            border = np.max(np.abs(local[..., :2]) / half, axis=-1) / local[..., 2]
        take = (local[..., 2] > 0) & (border < best)
        best[take], face[take] = border[take], index
        pixels = camera.img_from_cam(local[take].astype(np.float64)) - 0.5
        map_x[take], map_y[take] = pixels[:, 0], pixels[:, 1]
    return face, map_x, map_y


class PhotoRenderer:
    """Renders shots as undistorted pictures; the pixel maps are kept per camera because all images share them."""

    def __init__(self, sphere_width: int = SPHERE_WIDTH_PX) -> None:
        self.sphere_width = sphere_width
        self._maps: dict[Any, tuple[PixelMap, list[float]]] = {}

    def pixel_map(self, shot: Shot) -> tuple[PixelMap, list[float]]:
        key = tuple(camera.camera_id for camera in shot.cameras)
        if key not in self._maps:
            self._maps[key] = (_sphere_map(shot, self.sphere_width), [360.0, 180.0]) if shot.spherical else _perspective_map(shot.cameras[0])
        return self._maps[key]

    def image(self, shot: Shot, sources: list[np.ndarray] | None = None) -> np.ndarray:
        """The picture WITHOUT pixelation (never written to a file), from the stored pixels of the source images.

        Spheres are always built from the cube faces, the pixels their masks belong to: the source panorama could have
        been replaced since. Rays outside a face take its border pixel, in the picture as well as in :meth:`mask`.
        """
        (face, x, y), _fov = self.pixel_map(shot)
        result = np.zeros((*face.shape, 3), np.uint8)
        for index, path in enumerate(shot.images):
            source = read_stored(path) if sources is None else sources[index]
            if source is None:
                raise ValueError("image unreadable")
            _check_shape(source, shot.cameras[index])
            camera = shot.cameras[index]
            # width of this source in output pixels
            wanted = face.shape[1] * (camera.width / camera.focal_length_x / (2 * np.pi) if shot.spherical else 1)
            if source.shape[1] > 1.5 * wanted:
                small = cv2.resize(source, None, fx=wanted / source.shape[1], fy=wanted / source.shape[1], interpolation=cv2.INTER_AREA)
            else:
                small = source
            fx, fy = small.shape[1] / camera.width, small.shape[0] / camera.height
            part = cv2.remap(small, (x + 0.5) * fx - 0.5, (y + 0.5) * fy - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            result[face == index] = part[face == index]
        return result

    def mask(self, shot: Shot, masks: list[np.ndarray]) -> np.ndarray:
        """The privacy masks of the source images in the geometry of :meth:`image`."""
        (face, x, y), _fov = self.pixel_map(shot)
        result = np.zeros(face.shape, np.uint8)
        for index, mask in enumerate(masks):
            _check_shape(mask, shot.cameras[index])
            take = face == index
            columns = ((x[take] + 0.5) * mask.shape[1] / shot.cameras[index].width).astype(int).clip(0, mask.shape[1] - 1)
            rows = ((y[take] + 0.5) * mask.shape[0] / shot.cameras[index].height).astype(int).clip(0, mask.shape[0] - 1)
            result[take] = mask[rows, columns]
        return result


def _check_shape(pixels: np.ndarray, camera: Any) -> None:
    if pixels.ndim < 2 or abs(pixels.shape[1] / pixels.shape[0] - camera.width / camera.height) > 0.01 * camera.width / camera.height:
        raise ValueError("image and camera have different proportions")


def _keep_tags_visible(image: np.ndarray, mask: np.ndarray) -> None:
    """Take AprilTags out of the screen and plate masks (persons are always pixelated)."""
    from samcloud.assistant.visual.privacy_masks import MASK_NONE, MASK_PLATE, MASK_SCREEN
    from samcloud.control_points.apriltags import detect_apriltags_in_image

    flat = (mask == MASK_SCREEN) | (mask == MASK_PLATE)
    if not flat.any():
        return
    for tag in detect_apriltags_in_image(image, ""):
        corners = np.asarray(tag.corners)
        area = np.zeros(mask.shape, np.uint8)
        cv2.fillConvexPoly(area, np.round(corners.mean(axis=0) + (corners - corners.mean(axis=0)) * 1.4).astype(np.int32), 1)
        mask[(area == 1) & flat] = MASK_NONE


def _jpeg(pixels: np.ndarray, quality: int) -> bytes:
    ok, encoded = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError("photo could not be encoded")
    return encoded.tobytes()


def _encode(pixels: np.ndarray, spherical: bool) -> tuple[bytes, bytes]:
    edge = SPHERE_PREVIEW_PX if spherical else PHOTO_PREVIEW_PX
    scale = min(1.0, edge / max(pixels.shape[:2]))
    small = cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return _jpeg(pixels, 82), _jpeg(small, 70)


def private_photo(project_dir: Path, shot: Shot, renderer: PhotoRenderer) -> np.ndarray | None:
    """The pixelated picture of ``shot``, or ``None`` when one of its source images has no valid privacy mask."""
    from samcloud.assistant.visual.privacy_masks import apply_privacy, masked_pixels, was_pixelated

    sources = [masked_pixels(project_dir, path) for path in shot.images]
    if any(source is None for source in sources):
        return None
    mask = renderer.mask(shot, [mask for _pixels, mask in sources])
    image = renderer.image(shot, [pixels for pixels, _mask in sources])
    _keep_tags_visible(image, mask)
    private = apply_privacy(image, mask)
    if not was_pixelated(image, private, mask):
        raise ValueError("pixelation incomplete")
    return private


# ------------------------------------------------------------------------------------------------
# package
# ------------------------------------------------------------------------------------------------

def estimate(project_dir: Path | str) -> dict[str, Any]:
    """``{"total", "selected", "size_mb"}`` for the share dialog; the size is extrapolated from one encoded sample."""
    shots = project_shots(project_dir)
    selected = select_shots(shots)
    size = 0.0
    renderer = PhotoRenderer()
    for spherical in (True, False):
        same = [shot for shot in selected if shot.spherical == spherical]
        if same:
            size += len(same) * sum(map(len, _encode(renderer.image(same[len(same) // 2]), spherical))) / 1e6
    return {"total": len(shots), "selected": len(selected), "size_mb": round(size, 1)}


def _quaternion(rotation: np.ndarray) -> list[float]:
    import pycolmap

    return [round(float(value), 7) for value in pycolmap.Rotation3d(rotation).quat]


def write_camera_list(package_dir: Path, cameras: list[dict[str, Any]], levels: dict[str, list[float]]) -> None:
    """Write ``data/photos.json`` (format: module docstring)."""
    target = Path(package_dir) / export.PHOTO_LIST
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"version": 1, "cameras": cameras, "levels": levels}, separators=(",", ":")), encoding="utf-8")


def _level_matrices(project_dir: Path, level_keys: Iterable[str]) -> dict[str, list[float]]:
    from samcloud.app.ifc_overlay import glb_to_cloud_matrix

    matrices: dict[str, list[float]] = {}
    for key in level_keys:
        try:
            matrix, frame = glb_to_cloud_matrix(project_dir, key)
        except Exception as error:  # noqa: BLE001 - that model only gets no photo switch
            LOGGER.warning("share photos: no frame for IFC level %s: %s", key, error)
            continue
        if frame != "identity":  # not aligned with the cloud: photos would be in the wrong place
            matrices[key] = [float(value) for value in np.asarray(matrix).reshape(-1)]
    return matrices


def add_photos(project_dir: Path | str, package_dir: Path | str, level_keys: Iterable[str],
               progress: Callable[[float, str], None], check: Callable[[], None]) -> dict[str, int]:
    """Add pixelated photos, camera list and photo viewer to a built project package.

    Returns ``{"included", "withheld"}``. Without any usable photo the package stays exactly as it was.
    """
    from samcloud.assistant.visual.privacy_masks import ensure_privacy_masks, privacy_session

    directory, package = Path(project_dir).resolve(), Path(package_dir)
    progress(0.0, "")
    try:
        shots = select_shots(project_shots(directory))
    except Exception as error:  # noqa: BLE001 - a share without photos is still useful, the dialog tells it
        LOGGER.warning("share photos: camera data unavailable: %s", error)
        shots = []

    def heartbeat(done: int, total: int, _built: int) -> None:
        check()  # raises into the mask build, which stops there
        progress(0.7 * done / max(total, 1), f"{done} / {total}")

    if shots:
        with privacy_session():
            status = ensure_privacy_masks(directory, [str(path) for shot in shots for path in shot.images], heartbeat=heartbeat)
        check()
        if status.get("reason"):
            LOGGER.warning("share photos: %s", status["reason"])
    renderer = PhotoRenderer()
    cameras: list[dict[str, Any]] = []
    for index, shot in enumerate(shots):
        check()
        progress(0.7 + 0.3 * index / len(shots), f"{index} / {len(shots)}")
        try:
            pixels = private_photo(directory, shot, renderer)
            if pixels is None:
                continue
            pixels, rotation, fov = _turned(pixels, shot.rotation, renderer.pixel_map(shot)[1], upright_turns(shot))
            full, preview = _encode(pixels, shot.spherical)
        except Exception as error:  # noqa: BLE001 - leave this image out, never fall back to the original
            LOGGER.warning("share photos: image left out: %s", error)
            continue
        name = f"{len(cameras) + 1:04d}"
        folder = package / export.PHOTO_DIRECTORY
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.jpg").write_bytes(full)
        (folder / f"{name}_s.jpg").write_bytes(preview)
        cameras.append({
            "name": name, "group": shot.group, "kind": shot.kind, "order": len(cameras) + 1,
            "position": [round(float(value), 4) for value in shot.position], "rotation": _quaternion(rotation),
            "projection": "spherical" if shot.spherical else "perspective",
            "fov": [round(value, 5) for value in fov],
            "image": f"photos/{name}.jpg", "preview": f"photos/{name}_s.jpg",
        })
    if cameras:
        write_camera_list(package, cameras, _level_matrices(directory, level_keys))
        install_viewer(package)
    progress(1.0, "")
    return {"included": len(cameras), "withheld": len(shots) - len(cameras)}


def install_viewer(package: Path) -> None:
    """Add the photo viewer to the point cloud and IFC pages of a built package (packages without photos keep theirs)."""
    export._copy_tree(PHOTO_TEMPLATE_DIRECTORY, package)
    three = package / "lib" / "three" / "three.module.js"
    if not three.is_file():
        three.parent.mkdir(parents=True, exist_ok=True)
        three.write_bytes((PROJECT_ROOT / "assets" / "vendor" / "three" / "three.module.js").read_bytes())
    for page, root in ((package / "pc" / "index.html", "../"), (package / "ifc.html", "")):
        if not page.is_file():
            continue
        html = page.read_text(encoding="utf-8")
        html = html.replace("</head>", f'<link rel="stylesheet" href="{root}css/photos.css">\n</head>', 1)
        html = html.replace("</body>", f'<script type="module" src="{root}js/photo_viewer.js"></script>\n</body>', 1)
        page.write_text(html, encoding="utf-8")
    viewer = package / "js" / "ifc_viewer.js"
    if viewer.is_file():
        with viewer.open("a", encoding="utf-8") as script:
            script.write("\nwindow.samcloudIfcShare = { state, requestDraw };\n")
