# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Ported from our own project Nomivox, commit 8ad43b41.
"""Foundation API access: bounded buffers, scaled values, no source writes."""

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Iterator
import warnings
import xml.etree.ElementTree as ElementTree

import cv2
import numpy as np
from PIL import Image, ImageFile
from pye57 import libe57 as lib

from .cameras import Camera

_MAX_PIXELS = 150_000_000
_MAX_HEADER = 1024 * 1024
_REPRESENTATIONS = ("sphericalRepresentation", "pinholeRepresentation", "cylindricalRepresentation")
_RGB = ("colorRed", "colorGreen", "colorBlue")
_CARTESIAN = ("cartesianX", "cartesianY", "cartesianZ")
_SPHERICAL = ("sphericalRange", "sphericalAzimuth", "sphericalElevation")


def metadata(node):
    """Read node values and point prototypes without loading point records or blobs."""
    if isinstance(node, lib.StructureNode):
        return {node[i].elementName(): metadata(node[i]) for i in range(node.childCount())}
    if isinstance(node, lib.VectorNode):
        return [metadata(node[i]) for i in range(node.childCount())]
    if isinstance(node, lib.CompressedVectorNode):
        proto = lib.StructureNode(node.prototype())
        fields = {}
        for i in range(proto.childCount()):
            field = proto[i]
            description = {"type": type(field).__name__.removesuffix("Node")}
            for attribute in ("minimum", "maximum", "scale", "offset"):
                if hasattr(field, attribute):
                    description[attribute] = getattr(field, attribute)()
            if hasattr(field, "precision"):
                description["precision"] = str(field.precision())
            fields[field.elementName()] = description
        return {"record_count": node.childCount(), "fields": fields}
    if isinstance(node, lib.BlobNode):
        return {"byte_count": node.byteCount()}
    if isinstance(node, lib.ScaledIntegerNode):
        return node.scaledValue()
    return node.value()


def _coordinates(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if all(k in data for k in _CARTESIAN):
        xyz = np.column_stack([data[k] for k in _CARTESIAN])
        state = data.get("cartesianInvalidState", np.zeros(len(xyz), np.uint8))
        valid = (state == 0) & np.isfinite(xyz).all(axis=1)
    elif all(k in data for k in _SPHERICAL):
        radius, azimuth, elevation = (data[k] for k in _SPHERICAL)
        xyz = np.column_stack((radius * np.cos(elevation) * np.cos(azimuth),
                               radius * np.cos(elevation) * np.sin(azimuth),
                               radius * np.sin(elevation)))
        state = data.get("sphericalInvalidState", np.zeros(len(xyz), np.uint8))
        valid = (state == 0) & (radius >= 0) & np.isfinite(xyz).all(axis=1)
    else:
        raise ValueError("No complete Cartesian or spherical coordinate fields")
    # Zero range is not discarded without an explicit invalid-state flag.
    return xyz, valid


def _color_range(scan, proto, channel):
    limits = scan["colorLimits"] if scan.isDefined("colorLimits") else None
    field = proto[channel]
    values = []
    for suffix in ("Minimum", "Maximum"):
        key = channel + suffix
        if limits is not None and limits.isDefined(key):
            value = metadata(limits[key])
        else:
            value = field.minimum() if suffix == "Minimum" else field.maximum()
            if isinstance(field, lib.ScaledIntegerNode):
                value = value * field.scale() + field.offset()
        values.append(float(value))
    low, high = values
    if not np.isfinite([low, high, high - low]).all() or high <= low:
        raise ValueError(f"Invalid color range for {channel}")
    return low, high


def _image_header(blob, camera, formats):
    """Check the encoded dimensions before allocating a decoded panorama."""
    if camera.width * camera.height > _MAX_PIXELS:
        raise ValueError("Image exceeds the pixel limit")
    parser = ImageFile.Parser()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        end = min(blob.byteCount(), _MAX_HEADER)
        for offset in range(0, end, 4096):
            part = np.empty(min(4096, end - offset), np.uint8)
            blob.read(part, offset, len(part))
            parser.feed(part.tobytes())
            if parser.image:
                with parser.image as image:
                    if image.format not in formats or image.size != (camera.width, camera.height):
                        raise ValueError("Encoded image does not match the E57 header")
                return
    raise ValueError("Missing or oversized image header")


def _decode(blob, camera, flags):
    size = blob.byteCount()
    if size > 4 * _MAX_PIXELS + _MAX_HEADER:
        raise ValueError("Encoded image exceeds the byte limit")
    data = np.empty(size, np.uint8)
    for offset in range(0, size, _MAX_HEADER):
        part = data[offset:offset + _MAX_HEADER]
        blob.read(part, offset, len(part))
    image = cv2.imdecode(data, flags | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape[:2] != (camera.height, camera.width):
        raise ValueError("Cannot decode the embedded image")
    return image


@dataclass
class PointChunk:
    """Owned arrays in scan coordinates. Apply scan_pose to get world coordinates.

    Points with zero range are passed through as valid; the caller must filter them.
    """
    start: int
    scan_index: int
    xyz: np.ndarray
    valid: np.ndarray
    rgb: np.ndarray | None
    intensity: np.ndarray | None
    time_stamp: np.ndarray | None


class E57Reader:
    def __init__(self, path: Path | str):
        self.path = Path(path).resolve(strict=True)
        self.file = lib.ImageFile(str(self.path), "r")
        self.root = self.file.root()
        self._blobs = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.file.close()

    def vector(self, name: str):
        return self.root[name] if self.root.isDefined(name) else None

    def scan_metadata(self, scan_index: int) -> dict:
        return metadata(self.root["data3D"][scan_index])

    def image_metadata(self, image_index: int) -> dict:
        return metadata(self.root["images2D"][image_index])

    def chunks(self, scan_index: int, capacity: int = 100_000, limit: int | None = None,
               fields: tuple[str, ...] = ("xyz", "rgb", "intensity", "timeStamp")) -> Iterator[PointChunk]:
        """Read XYZ and validity plus the requested optional channels, skipping extensions."""
        if capacity < 1 or (limit is not None and limit < 0):
            raise ValueError("Capacity must be positive and limit nonnegative")
        if set(fields) - {"xyz", "rgb", "intensity", "timeStamp"}:
            raise ValueError("Unknown point field")
        scan = self.root["data3D"][scan_index]
        cv = scan["points"]
        count = cv.childCount() if limit is None else min(cv.childCount(), limit)
        if count == 0:
            return
        capacity = min(capacity, count)
        proto = lib.StructureNode(cv.prototype())
        if all(proto.isDefined(k) for k in _CARTESIAN):
            names = [*_CARTESIAN, "cartesianInvalidState"]
        elif all(proto.isDefined(k) for k in _SPHERICAL):
            names = [*_SPHERICAL, "sphericalInvalidState"]
        else:
            raise ValueError("No complete Cartesian or spherical coordinate fields")
        ranges = {}
        if "rgb" in fields and all(proto.isDefined(k) for k in _RGB):
            ranges = {k: _color_range(scan, proto, k) for k in _RGB}
            names.extend(_RGB)
        names.extend(k for k in ("intensity", "timeStamp") if k in fields)
        arrays, buffers = {}, lib.VectorSourceDestBuffer()
        for name in names:
            if not proto.isDefined(name):
                continue
            if not isinstance(proto[name], (lib.IntegerNode, lib.ScaledIntegerNode, lib.FloatNode)):
                raise ValueError(f"Unsupported nonnumeric point field: {name}")
            array = np.empty(capacity, np.float64)
            arrays[name] = array
            buffers.append(lib.SourceDestBuffer(self.file, name, array, capacity, True, True))
        reader = cv.reader(buffers)
        start = 0
        try:
            while start < count:
                n = min(reader.read(), count - start)
                if n == 0:
                    raise ValueError(f"Unexpected end of scan {scan_index} at record {start}")
                data = {k: a[:n] for k, a in arrays.items()}
                xyz, valid = _coordinates(data)
                rgb = None
                if ranges:
                    rgb = np.empty((n, 3), np.uint8)
                    for i, (key, (low, high)) in enumerate(ranges.items()):
                        scaled = (np.clip(data[key], low, high) - low) / (high - low)
                        rgb[:, i] = np.rint(255 * np.nan_to_num(scaled))
                yield PointChunk(start, scan_index, xyz, valid, rgb,
                                 data["intensity"].copy() if "intensity" in data else None,
                                 data["timeStamp"].copy() if "timeStamp" in data else None)
                start += n
        finally:
            reader.close()

    def _blob_ranges(self) -> list[dict[str, tuple[int, int]]]:
        """Physical (offset, length) of every image blob by element name, from the XML section."""
        with open(self.path, "rb") as handle:
            _, _, _, _, offset, length, page = struct.unpack("<8sIIQQQQ", handle.read(48))
            skip = offset % page
            handle.seek(offset - skip)
            raw = np.frombuffer(handle.read(((skip + length) // (page - 4) + 1) * page), np.uint8)
        # Every page ends with a 4 byte checksum.
        text = raw[:len(raw) // page * page].reshape(-1, page)[:, :page - 4].tobytes()[skip:skip + length]
        namespace = "{http://www.astm.org/COMMIT/E57/2010-e57-v1.0}"
        images = ElementTree.fromstring(text).find(namespace + "images2D")
        return [{node.tag.removeprefix(namespace): (int(node.get("fileOffset")), int(node.get("length")))
                 for node in image.iter() if node.get("type") == "Blob"}
                for image in (images if images is not None else ())]

    def _prefetch(self, image_index: int, name: str) -> None:
        """Read a blob in large blocks into the system's file cache.

        libE57 reads single 1 KB pages; uncached that took minutes for one 20 MB panorama. The data itself still
        comes from libE57, including its checksum test.
        """
        try:
            if self._blobs is None:
                self._blobs = self._blob_ranges()
            offset, length = self._blobs[image_index][name]
            with open(self.path, "rb", buffering=0) as handle:
                handle.seek(offset)
                remaining = (length // 1020 + 3) * 1024
                while remaining > 0 and (part := handle.read(min(remaining, 1 << 24))):
                    remaining -= len(part)
        except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error, ElementTree.ParseError):
            self._blobs = self._blobs or []  # only slower without the prefetch

    def _image_source(self, image_index):
        node = self.root["images2D"][image_index]
        for kind in _REPRESENTATIONS:
            if not node.isDefined(kind):
                continue
            rep = node[kind]
            camera = Camera(kind, metadata(rep))
            for name, fmt in (("jpegImage", "JPEG"), ("pngImage", "PNG")):
                if rep.isDefined(name):
                    blob = rep[name]
                    _image_header(blob, camera, (fmt,))
                    return camera, rep, blob
        raise ValueError("No projectable JPEG or PNG image")

    def image_camera(self, image_index: int) -> Camera:
        """Validate the image header and return its projection model."""
        return self._image_source(image_index)[0]

    def read_image(self, image_index: int) -> np.ndarray:
        """Decode one image in its original orientation as uint8 BGR."""
        camera, rep, blob = self._image_source(image_index)
        self._prefetch(image_index, "jpegImage" if rep.isDefined("jpegImage") else "pngImage")
        return _decode(blob, camera, cv2.IMREAD_COLOR)

    def read_mask(self, image_index: int) -> np.ndarray | None:
        """Decode the optional imageMask as a single uint8 channel."""
        camera, rep, _ = self._image_source(image_index)
        if not rep.isDefined("imageMask"):
            return None
        blob = rep["imageMask"]
        self._prefetch(image_index, "imageMask")
        _image_header(blob, camera, ("PNG", "JPEG"))
        return _decode(blob, camera, cv2.IMREAD_GRAYSCALE)
