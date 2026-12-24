# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Small, reusable E57 inputs with known geometry and embedded panoramas."""

from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from pye57 import libe57 as lib

LV95 = (2_665_911.244692744, 1_207_309.592149498, 448.879846768)
CRS = 'PROJCS["CH1903+ / LV95",UNIT["metre",1]]'
ROTATION = (2 ** -.5, 0., 0., 2 ** -.5)  # A quarter turn around +Z.
LOCAL = np.array([[2., 0., 0.], [0., 2., 0.], [0., -2., 0.], [2., 0., 2.],
                  [-2., 0., 0.], [.123456789, .987654321, -1.], [1., 1., .25]])
SLAM_XYZ = np.array([[-5., -3., -1.], [40., 3., 2.], [1.12345678, -.23456789, .35],
                     [3., 1., .25], [4., 2., .5], [5., 1., .75], [6., 0., 1.]])
RGB16 = np.array([[0, 32768, 65535], [65535, 257, 0], [128, 129, 32767],
                  [1024, 4096, 8192], [60000, 20000, 40000], [0, 0, 0], [65535, 65535, 65535]])
TIMES = 1_790_783_791.5 + np.arange(len(SLAM_XYZ)) * .125


@contextmanager
def _file(path):
    if Path(path).exists():
        raise FileExistsError(path)
    f = lib.ImageFile(str(path), "w")
    try:
        f.extensionsAdd("", lib.E57_V1_0_URI)
        f.extensionsAdd("rlms", "urn:example:scan")
        root = f.root()
        root.set("formatName", lib.StringNode(f, "ASTM E57 3D Imaging Data File"))
        root.set("versionMajor", lib.IntegerNode(f, 1))
        root.set("versionMinor", lib.IntegerNode(f, 0))
        root.set("guid", lib.StringNode(f, str(uuid4())))
        root.set("coordinateMetadata", lib.StringNode(f, CRS))
        root.set("data3D", lib.VectorNode(f, True))
        root.set("images2D", lib.VectorNode(f, True))
        yield f
    finally:
        f.close()


def _pose(f, position, rotation=ROTATION):
    pose = lib.StructureNode(f)
    for name, keys, values in (("rotation", "wxyz", rotation), ("translation", "xyz", position)):
        node = lib.StructureNode(f)
        for key, value in zip(keys, values):
            node.set(key, lib.FloatNode(f, float(value)))
        pose.set(name, node)
    return pose


def _scan(f, index, xyz, position, *, rotation=ROTATION, attributes=True, color_limits=True):
    slam = position is None
    guid = f"/TEST/SCANS/Station {index + 1}/SINGLESCANS/001"
    scan = lib.StructureNode(f)
    scan.set("guid", lib.StringNode(f, guid))
    if index == 0:
        scan.set("name", lib.StringNode(f, "Mobile" if slam else "Entrance – East"))
    if not slam:
        scan.set("pose", _pose(f, position, rotation))
    bounds = lib.StructureNode(f)
    proto = lib.StructureNode(f)
    data = {}
    for axis, values in zip("xyz", xyz.T):
        bounds.set(axis + "Minimum", lib.FloatNode(f, values.min()))
        bounds.set(axis + "Maximum", lib.FloatNode(f, values.max()))
        name = "cartesian" + axis.upper()
        data[name] = values.copy()
        proto.set(name, lib.FloatNode(f, 0., lib.E57_DOUBLE))
    scan.set("cartesianBounds", bounds)
    proto.set("rlms:amplitude", lib.IntegerNode(f, 0, 0, 65535))
    data["rlms:amplitude"] = np.arange(len(xyz), dtype=np.int64) % 65536
    if attributes:
        limits = lib.StructureNode(f)
        for name, channel in zip(("colorRed", "colorGreen", "colorBlue"), RGB16.T):
            # The wider TLS prototype tests that explicit colorLimits take precedence.
            proto.set(name, lib.IntegerNode(f, 0, 0, 65535))
            data[name] = channel.copy() if slam else channel // 257
            limits.set(name + "Minimum", lib.IntegerNode(f, 0))
            limits.set(name + "Maximum", lib.IntegerNode(f, 65535 if slam else 255))
        if color_limits:
            scan.set("colorLimits", limits)
        proto.set("intensity", lib.ScaledIntegerNode(f, 0, 0, 300000, .01, 0.))
        data["intensity"] = np.arange(len(xyz)) * 12.25
    if slam:
        proto.set("timeStamp", lib.FloatNode(f, 0., lib.E57_DOUBLE))
        data["timeStamp"] = TIMES[0] + np.arange(len(xyz)) * .125
    points = lib.CompressedVectorNode(f, proto, lib.VectorNode(f, True))
    scan.set("points", points)
    f.root()["data3D"].append(scan)
    buffers = lib.VectorSourceDestBuffer()
    for key, values in data.items():
        buffers.append(lib.SourceDestBuffer(f, key, values, len(xyz), True, True))
    writer = points.writer(buffers)
    try:
        writer.write(len(xyz))
    finally:
        writer.close()
    return guid


def _image(f, guid, position, name, *, rotation=ROTATION, panorama=None, mask=False, png=False, camera=None):
    image = lib.StructureNode(f)
    image.set("guid", lib.StringNode(f, str(uuid4())))
    image.set("name", lib.StringNode(f, name))
    image.set("associatedData3DGuid", lib.StringNode(f, guid))
    image.set("pose", _pose(f, position, rotation))
    rep = lib.StructureNode(f)
    h, w = (128, 256) if panorama is None else panorama.shape[:2]
    rep.set("imageWidth", lib.IntegerNode(f, w))
    rep.set("imageHeight", lib.IntegerNode(f, h))
    if camera is None:
        rep.set("pixelWidth", lib.FloatNode(f, 2 * np.pi / w))
        rep.set("pixelHeight", lib.FloatNode(f, np.pi / h))
    else:
        for key in ("pixelWidth", "pixelHeight", "focalLength", "principalPointX", "principalPointY"):
            rep.set(key, lib.FloatNode(f, camera.params[key]))
    image.set("sphericalRepresentation" if camera is None else camera.kind, rep)
    f.root()["images2D"].append(image)

    def blob(key, extension, pixels):
        ok, encoded = cv2.imencode(extension, pixels)
        assert ok
        node = lib.BlobNode(f, encoded.size)
        rep.set(key, node)
        node.write(encoded, 0, encoded.size)

    if panorama is None:
        panorama = np.zeros((h, w, 3), np.uint8)
        # BGR marks for +X, +Y, -Y and the direction halfway from +X to +Z.
        for x, y, color in ((128, 64, (0, 0, 255)), (64, 64, (0, 255, 0)),
                            (192, 64, (255, 0, 0)), (128, 32, (0, 255, 255))):
            panorama[y-8:y+8, x-8:x+8] = color
    if png:
        blob("pngImage", ".png", panorama)
    else:
        blob("jpegImage", ".jpg", panorama)
    if mask:
        valid = np.full((h, w), 255, np.uint8)
        valid[-h // 8:] = 0
        blob("imageMask", ".png", valid)


def write_tls(path: Path, *, origin=LV95, image_count=2, attributes=True, png=False) -> Path:
    """Two stations four metres apart. Set image_count to 0 or 1 for incomplete coverage."""
    if image_count not in (0, 1, 2):
        raise ValueError("Expected zero, one or two station images")
    with _file(path) as f:
        for index in range(2):
            position = np.asarray(origin, np.float64) + [4. * index, 0., 0.]
            guid = _scan(f, index, LOCAL, position, attributes=attributes)
            if index < image_count:
                _image(f, guid, position, f"Panorama {index + 1}", mask=True, png=png)
    return path


def write_slam(path: Path, *, origin=LV95, image_count=12, color_limits=True) -> Path:
    """One unposed block in world coordinates with timestamped images along +X."""
    origin = np.asarray(origin, np.float64)
    with _file(path) as f:
        guid = _scan(f, 0, origin + SLAM_XYZ, None, color_limits=color_limits)
        for index in range(image_count):
            _image(f, guid, origin + [index * 2., 0., 0.], f"{TIMES[0] + index * .0625:.6f}")
    return path


# Two rooms split by a 10 cm wall, with a pillar in the first one: (axis, position, low, high) of every surface.
ROOMS = [(axis, value, low, high) for x0, x1 in ((0., 3.), (3.1, 6.)) for axis, value, low, high in (
    (0, x0, (0., 0.), (3., 2.5)), (0, x1, (0., 0.), (3., 2.5)), (1, 0., (x0, 0.), (x1, 2.5)),
    (1, 3., (x0, 0.), (x1, 2.5)), (2, 0., (x0, 0.), (x1, 3.)), (2, 2.5, (x0, 0.), (x1, 3.)))]
ROOMS += [(0, .6, (1.8, 0.), (2.1, 2.5)), (0, .9, (1.8, 0.), (2.1, 2.5)),
          (1, 1.8, (.6, 0.), (.9, 2.5)), (1, 2.1, (.6, 0.), (.9, 2.5))]
SCANNERS = np.array([[1.9, 1.1, 1.5], [4.4, 1.6, 1.5]])
CAMERAS = SCANNERS + [[.1, .12, .08], [-.12, .09, .08]]  # 17 cm parallax
ROOM_ROTATIONS = ((.9238795, .02, .01, .3826834), (.2, -.03, .02, -.97))
MARKS = np.array([[1.9, 0., 1.4], [0., 1., 1.], [3., 1.3, 1.2], [2.2, 3., 2.], [1.4, .8, 2.5], [2.4, .5, 0.]])
MARK_COLORS = ((0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0))


def unit(quaternion):
    return np.asarray(quaternion) / np.linalg.norm(quaternion)


def cast(origin, directions):
    """Distance factor to the first surface along every direction."""
    result = np.full(len(directions), np.inf)
    for axis, value, low, high in ROOMS:
        other = [a for a in range(3) if a != axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (value - origin[axis]) / directions[:, axis]
            hit = origin[other] + t[:, None] * directions[:, other]
            inside = (t > 1e-9) & (hit >= np.subtract(low, 1e-9)).all(axis=1) & (hit <= np.add(high, 1e-9)).all(axis=1)
        result[inside] = np.minimum(result[inside], t[inside])
    return result


def room_points(origins, spacing=.02):
    """Jittered surface points that at least one of the origins sees."""
    rng, parts = np.random.default_rng(3), []
    for axis, value, low, high in ROOMS:
        grid = np.stack(np.meshgrid(*(np.arange(a + spacing / 2, b, spacing) for a, b in zip(low, high))), -1)
        grid = grid.reshape(-1, 2) + rng.uniform(-.3, .3, (grid.size // 2, 2)) * spacing
        parts.append(np.insert(grid, axis, value, axis=1))
    points = np.concatenate(parts)
    seen = np.zeros(len(points), bool)
    for origin in origins:
        seen |= cast(origin, points - origin) > 1 - 1e-6
    return points[seen]


def _panorama(position, rotation, width=2048, camera=None):
    from samcloud.scan.cameras import Camera, Pose

    camera = camera or Camera("sphericalRepresentation", dict(imageWidth=width, imageHeight=width // 2,
                                                    pixelWidth=2 * np.pi / width, pixelHeight=2 * np.pi / width))
    pose = Pose.from_dict({"rotation": dict(zip("wxyz", unit(rotation))), "translation": dict(zip("xyz", position))})
    width, height = camera.width, camera.height
    panorama = np.full((height, width, 3), 60, np.uint8)
    uv, _, inside = camera.project(pose.from_world(MARKS))
    seen = inside & (cast(position, MARKS - position) > 1 - 1e-6)
    for (u, v), color, visible in zip(uv, MARK_COLORS, seen):
        if visible:
            y, x = np.mgrid[:height, :width] + .5
            angle = camera.rays(np.column_stack((x.ravel(), y.ravel()))) @ camera.rays([[u, v]])[0]
            panorama[angle.reshape(x.shape) > np.cos(np.radians(1.5))] = color
    return panorama


# Looks down to the floor and one wall. Off-centre principal point and different edges, so no axis can be mixed up.
PINHOLE = dict(imageWidth=1200, imageHeight=900, pixelWidth=1e-5, pixelHeight=1e-5, focalLength=4.5e-3,
               principalPointX=560., principalPointY=470.)
PINHOLE_FORWARD = (.35, -1., -.7)


def _pinhole_rotation():
    """Quaternion of a camera with x right, y up and z backwards, built without the code under test."""
    from scipy.spatial.transform import Rotation

    back = -np.array(PINHOLE_FORWARD) / np.linalg.norm(PINHOLE_FORWARD)
    right = np.cross([0., 0., 1.], back)
    right /= np.linalg.norm(right)
    return Rotation.from_matrix(np.column_stack((right, np.cross(back, right), back))).as_quat()[[3, 0, 1, 2]]


def write_rooms(path: Path, *, slam=False, origin=LV95, pinhole=False) -> Path:
    """Static: one station per room. SLAM: one world-coordinate block and six panoramas along the rooms.

    ``pinhole`` adds a perspective photo to the first static station.
    """
    from samcloud.scan.cameras import Pose

    origin = np.asarray(origin, np.float64)
    with _file(path) as f:
        if slam:
            guid = _scan(f, 0, room_points(SCANNERS) + origin, None, attributes=False)
            track = [CAMERAS[0] + [.3 * i, 0., 0.] for i in range(3)] + [CAMERAS[1] + [.3 * i, 0., 0.] for i in range(3)]
            for index, position in enumerate(track):
                rotation = ROOM_ROTATIONS[index % 2]
                _image(f, guid, position + origin, f"Image {index}", rotation=unit(rotation),
                       panorama=_panorama(position, rotation))
        else:
            for index, (scanner, camera) in enumerate(zip(SCANNERS, CAMERAS)):
                rotation = unit(ROOM_ROTATIONS[index])
                pose = Pose.from_dict({"rotation": dict(zip("wxyz", rotation)), "translation": dict(zip("xyz", scanner))})
                guid = _scan(f, index, pose.from_world(room_points([scanner])), scanner + origin,
                             rotation=rotation, attributes=False)
                rotation = unit(ROOM_ROTATIONS[1 - index])
                _image(f, guid, camera + origin, f"Pano {index}", rotation=rotation, mask=index == 0, png=True,
                       panorama=_panorama(camera, rotation))
                if pinhole and index == 0:
                    from samcloud.scan.cameras import Camera

                    lens, rotation = Camera("pinholeRepresentation", PINHOLE), _pinhole_rotation()
                    _image(f, guid, camera + origin, "Photo", rotation=rotation, png=True, camera=lens,
                           panorama=_panorama(camera, rotation, camera=lens))
    return path
