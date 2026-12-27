# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Overview picture of the processing protocol: what was captured, seen from above.

Indoor: the orthophoto of every storey (without its ceiling), outdoor: the orthophoto of the surroundings, a combined
capture: both. A picture without usable content (a few islands of points seen through a window, an almost empty storey)
is left out. Without any usable orthophoto the top view is drawn from a sample of the classified cloud. Everything here
only reads the project.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)

MAX_PX = 1600            # long side a picture is read with
MASK_PX = 400            # long side of the mask the content is judged on
MIN_COVERAGE = 0.08      # connected content / whole picture; below: islands
MIN_FILL = 0.15          # content / its own box
MIN_PART = 0.10          # a separate part smaller than this share of the largest one is an outlier
MIN_LEVEL_SHARE = 0.08   # a storey with less content than this share of the largest storey is left out
MARGIN = 0.03
MAX_LEVELS = 9
SAMPLE_POINTS = 4_000_000
SAMPLE_BLOCK = 40         # points read in one go: a cloud sorted by place shows larger blocks as stripes
DETECT_POINTS = 1_000_000
MIN_STOREY_M = 2.0       # two floors closer than this are one storey (tables, landings)
MIN_FLOOR_SHARE = 0.25   # a storey with less floor than this share of the largest one is none
CELL_M = 0.25
MAX_CELLS = 4000          # cells per side of the storey grids; a larger place gets coarser cells
FAR_M = 1000.0           # a sample reaching further than this is searched for points far away from the place
FAR_BIN_M = 20.0
FAR_GAP_M = 100.0        # an empty stretch this long separates the place from points far away
CUT_ABOVE_FLOOR_M = 2.2
CEILING_CODE, FLOOR_CODE = 101, 102


@dataclass
class Picture:
    """A top view: RGB (uint8), mask of the pixels with content, metres per pixel (None: unknown)."""

    rgb: np.ndarray
    mask: np.ndarray
    kind: str = "level"          # "level" | "site"
    name: str = ""               # storey name
    pixel_m: float | None = None
    path: Path | None = None
    box: tuple[int, int, int, int] | None = None   # x0, y0, x1, y1 of the content
    area: float = 0.0                              # content in pixels (m2 when pixel_m is known)


# ------------------------------------------------------------------------------------------ reading


def read_picture(path: Path, max_px: int = MAX_PX) -> Picture:
    """Downscaled RGB and content mask of an ortho; large GeoTIFFs are read through their overviews."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        try:
            return _read_tiff(path, max_px)
        except Exception as error:  # noqa: BLE001 - fall through to PIL
            LOGGER.info("overview %s not readable with rasterio (%s), trying PIL", path.name, error)
    from PIL import Image

    with Image.open(path) as source:
        width = source.width
        source.draft("RGB", (max_px * 2, max_px * 2))
        image = source.convert("RGBA")
    image.thumbnail((max_px, max_px))
    data = np.asarray(image)
    rgb, mask = data[..., :3].copy(), data[..., 3] > 127
    if mask.all():  # no transparency: the background is white
        mask = (rgb < 250).any(axis=2)
    return Picture(rgb, mask, pixel_m=_pixel_size(path, width, image.width), path=path)


def _read_tiff(path: Path, max_px: int) -> Picture:
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(path) as dataset:
        scale = max(1.0, max(dataset.width, dataset.height) / max_px)
        shape = (max(1, round(dataset.height / scale)), max(1, round(dataset.width / scale)))
        bands = 3 if dataset.count >= 3 else 1
        data = dataset.read(list(range(1, bands + 1)), out_shape=(bands, *shape), resampling=Resampling.average).astype(float)
        valid = dataset.dataset_mask(out_shape=shape) > 127
        # a file in degrees has no pixel size in metres
        pixel = abs(dataset.transform.a) * scale if dataset.crs is None or dataset.crs.is_projected else None
    if bands == 1:
        data = np.repeat(data, 3, axis=0)
    if valid.any() and (data[:, valid].max() > 255 or data[:, valid].min() < 0):
        low, high = np.percentile(data[:, valid], (1, 99))
        data = (data - low) / max(high - low, 1e-9) * 255.0
    rgb = np.clip(np.nan_to_num(np.moveaxis(data, 0, -1)), 0, 255).astype(np.uint8)
    if valid.all():
        valid = (rgb < 250).any(axis=2)
    return Picture(rgb, valid, pixel_m=pixel, path=path)


def _pixel_size(path: Path, width: int, read_width: int) -> float | None:
    """Metres per pixel of a picture read ``read_width`` wide from a file ``width`` wide. ortho.json describes the full
    ortho: a smaller copy (preview.jpg, ortho_4096.jpg) needs its true width, else the size is unknown."""
    import json

    from PIL import Image

    try:
        record = json.loads((path.parent / "ortho.json").read_text(encoding="utf-8"))
        size = float(record["pixel_size"])
        if path.stem != "ortho":
            if record.get("width"):
                width = float(record["width"])
            else:
                with Image.open(path.parent / "ortho.png") as full:
                    width = full.width
    except (OSError, ValueError, KeyError, TypeError, Image.DecompressionBombError):
        return None
    return size * width / read_width if math.isfinite(size) and size > 0 else None


# ------------------------------------------------------------------------------------------ content


def measure(picture: Picture) -> bool:
    """Find the content (box and area, single outliers ignored); False for an empty or almost empty picture."""
    height, width = picture.mask.shape
    if not picture.mask.any() or picture.rgb[picture.mask].max() < 24:
        return False
    scale = min(1.0, MASK_PX / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = (cv2.resize(picture.mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= 0.3).astype(np.uint8)
    reach = max(3, round(max(size) * 0.015)) | 1
    closed = cv2.morphologyEx(cv2.copyMakeBorder(small, reach, reach, reach, reach, cv2.BORDER_CONSTANT, value=0),
                              cv2.MORPH_CLOSE, np.ones((reach, reach), np.uint8))
    solid = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))[reach:-reach, reach:-reach]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if count < 2:
        return False
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(areas >= MIN_PART * areas.max())
    content = np.isin(labels, keep)
    rows, columns = np.flatnonzero(content.any(axis=1)), np.flatnonzero(content.any(axis=0))
    x0, x1, y0, y1 = columns[0], columns[-1] + 1, rows[0], rows[-1] + 1
    filled = float(content.sum())
    if filled < MIN_COVERAGE * content.size or filled < MIN_FILL * (x1 - x0) * (y1 - y0):
        return False
    margin = max(2, round(MARGIN * max(x1 - x0, y1 - y0)))
    fx, fy = width / size[0], height / size[1]
    picture.box = (max(0, int((x0 - margin) * fx)), max(0, int((y0 - margin) * fy)),
                   min(width, math.ceil((x1 + margin) * fx)), min(height, math.ceil((y1 + margin) * fy)))
    picture.area = filled * fx * fy * (picture.pixel_m ** 2 if picture.pixel_m else 1.0)
    return True


def _usable(pictures: list[Picture]) -> list[Picture]:
    """Pictures with content; storeys that are tiny next to the largest one (points outside a window) are left out."""
    found = [picture for picture in pictures if measure(picture)]
    levels = [picture for picture in found if picture.kind == "level"]
    if len(levels) > 1 and (all(p.pixel_m for p in levels) or not any(p.pixel_m for p in levels)):
        largest = max(picture.area for picture in levels)
        found = [p for p in found if p.kind != "level" or p.area >= MIN_LEVEL_SHARE * largest]
    return found


# ---------------------------------------------------------------------------------------- selection


def _levels(project_dir: Path) -> list[tuple[str, str]]:
    """(folder, name) of the current storeys; without a DXF state every storey folder of the orthos."""
    from samcloud.dxf.state import load_state

    ortho = project_dir / "products" / "ortho"
    levels = [(str(level.get("id")), str(level.get("name") or level.get("id")))
              for level in load_state(project_dir).levels if isinstance(level, dict) and level.get("id")]
    if levels:
        return levels
    folders = sorted((p.name for p in ortho.glob("level_*") if p.is_dir()), key=lambda n: (len(n), n)) if ortho.is_dir() else []
    return [(name, name.removeprefix("level_")) for name in folders]


def captured_scene(project_dir: Path, class_set: str | None) -> str | None:
    """"both" for a combined photo capture and for a scan with stations inside and outside, else the class set."""
    import json

    from samcloud.scan_cad.project import is_combined

    if is_combined(project_dir):
        return "both"
    try:
        stations = json.loads((Path(project_dir) / "products" / "scan_views.json").read_text(encoding="utf-8"))["stations"]
        scenes = [station.get("scene") for station in stations]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return class_set
    # a single station in front of the door does not make a site
    return "both" if min(scenes.count("indoor"), scenes.count("outdoor")) >= max(2, 0.05 * len(scenes)) else class_set


def _first_readable(paths: list[Path], kind: str, name: str = "") -> Picture | None:
    """First picture of ``paths`` that can be read and has content."""
    for path in paths:
        if not path.is_file():
            continue
        try:
            picture = read_picture(path)
        except Exception as error:  # noqa: BLE001 - e.g. a file that is being written right now
            LOGGER.warning("overview image %s not usable: %s", path, error)
            continue
        picture.kind, picture.name = kind, name
        if measure(picture):
            return picture
    return None


def select_pictures(project_dir: Path, class_set: str | None) -> list[Picture]:
    """Usable orthophotos for the overview, storeys from the bottom up, the surroundings last; [] when there are none."""
    project_dir = Path(project_dir)
    ortho, environment = project_dir / "products" / "ortho", project_dir / "products" / "environment"

    def folder(name: str) -> list[Path]:
        return [ortho / name / file for file in ("ortho.png", "preview.jpg", "ortho_4096.jpg")]

    def levels() -> list[Picture]:
        found = [_first_readable(folder(level), "level", name) for level, name in _levels(project_dir)]
        return _usable([picture for picture in found if picture is not None])

    def site() -> list[Picture]:
        found = _first_readable([environment / "ortho_rgb.tif", *folder("site"), environment / "hillshade.png"], "site")
        return [found] if found else []

    if class_set == "both":
        return levels() + site()
    if class_set == "indoor":
        return levels()  # the surroundings of a flat are what its windows show: never its overview
    if class_set == "outdoor":
        return site() or levels()
    return levels() or site()


# ------------------------------------------------------------------------------------ cloud top view


def _sample_cloud(path: Path, limit: int = SAMPLE_POINTS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """xyz, rgb and class codes of at most ``limit`` points: small blocks spread evenly over the file."""
    from samcloud.dxf.las_source import classified_ply_source
    from samcloud.engine.export_las import _ply_vertex_dtype, read_ply_header

    source = classified_ply_source(path)
    offset, count = read_ply_header(path)
    if not count:
        raise ValueError("the classified cloud is empty")
    parts = []
    with path.open("rb") as handle:
        dtype = _ply_vertex_dtype(handle)
        if count <= limit:
            starts, block = [0], count
        else:
            block = min(SAMPLE_BLOCK, limit)
            starts = np.linspace(0, count - block, limit // block).astype(np.int64)
        for start in starts:
            handle.seek(offset + int(start) * dtype.itemsize)
            parts.append(np.frombuffer(handle.read(block * dtype.itemsize), dtype=dtype))
    points = np.concatenate(parts)
    xyz = np.column_stack([points[axis] for axis in "xyz"]).astype(np.float64)
    rgb = np.column_stack([points[channel] for channel in ("red", "green", "blue")]).astype(np.uint8)
    good = np.isfinite(xyz).all(axis=1)
    return xyz[good], rgb[good], source.classify(points["scalar_class"])[good]


def _draw(xyz: np.ndarray, rgb: np.ndarray, low: np.ndarray, high: np.ndarray, pixel: float) -> Picture:
    """Top view with pixels coarse enough to close the surfaces: a scan is dense at its stations and thin between them."""
    for _ in range(5):
        picture = _raster(xyz, rgb, low, high, pixel)
        surface = cv2.morphologyEx(picture.mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        if picture.mask.sum() >= 0.8 * surface.sum() or max(picture.mask.shape) < 500:
            break
        pixel *= 1.4
    return picture


def _raster(xyz: np.ndarray, rgb: np.ndarray, low: np.ndarray, high: np.ndarray, pixel: float) -> Picture:
    """Top view, north up: the highest point of a pixel wins, gaps between neighbouring points are closed."""
    shape = (int((high[1] - low[1]) / pixel) + 1, int((high[0] - low[0]) / pixel) + 1)
    column = np.floor((xyz[:, 0] - low[0]) / pixel).astype(np.int64)
    row = np.floor((high[1] - xyz[:, 1]) / pixel).astype(np.int64)
    inside = (column >= 0) & (column < shape[1]) & (row >= 0) & (row < shape[0])
    order = np.flatnonzero(inside)
    order = order[np.argsort(xyz[order, 2], kind="stable")]
    image, mask = np.zeros((*shape, 3), np.uint8), np.zeros(shape, np.uint8)
    image[row[order], column[order]] = rgb[order]
    mask[row[order], column[order]] = 1
    for _ in range(2):  # a gap takes the mean colour of its neighbours, the outline grows by no more than it shrinks
        weight = cv2.blur(mask.astype(np.float32), (3, 3))
        colour = cv2.blur(image.astype(np.float32) * mask[..., None], (3, 3))
        gap = (mask == 0) & (weight > 0.3)
        image[gap] = np.clip(colour[gap] / weight[gap][:, None], 0, 255).astype(np.uint8)
        mask[gap] = 1
    return Picture(image, mask.astype(bool), pixel_m=pixel)


def _near(xyz: np.ndarray) -> np.ndarray:
    """Mask of the captured place without points far away from it (stray points kilometres off): along every axis the
    stretch with the most points, up to the next empty gap. A sample within FAR_M is returned whole."""
    near = np.ones(len(xyz), bool)
    for axis in (0, 1, 2):
        values = xyz[near, axis]
        if not len(values) or np.ptp(values) <= FAR_M:
            continue
        bins, counts = np.unique(np.floor(values / FAR_BIN_M).astype(np.int64), return_counts=True)
        dense = counts >= max(2.0, 0.001 * counts.max())  # points scattered over kilometres fill no bin
        bins, counts = bins[dense], counts[dense]
        if not len(bins):
            continue
        run = np.concatenate([[0], np.cumsum(np.diff(bins) * FAR_BIN_M > FAR_GAP_M)])
        kept = bins[run == np.argmax(np.bincount(run, weights=counts))]
        near &= (xyz[:, axis] >= kept[0] * FAR_BIN_M) & (xyz[:, axis] < (kept[-1] + 1) * FAR_BIN_M)
    return near


def _cell_size(low: np.ndarray, high: np.ndarray) -> float:
    return max(CELL_M, float((high - low).max()) / MAX_CELLS)


def _cells(xy: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Occupied cells of a top view (row = y, column = x)."""
    cell = _cell_size(low, high)
    shape = np.ceil((high - low) / cell).astype(int) + 1
    grid = np.zeros((shape[1], shape[0]), np.uint8)
    index = np.floor((xy - low) / cell).astype(np.int64)
    index = index[((index >= 0) & (index < shape)).all(axis=1)]
    grid[index[:, 1], index[:, 0]] = 1
    return grid


def _storeys(xyz: np.ndarray, codes: np.ndarray, low: np.ndarray, high: np.ndarray) -> list[np.ndarray]:
    """Points of every storey without its ceiling, from the bottom up. The largest floors win: a table top or a landing
    less than a storey away from one is no floor. Only the place around floor and ceiling counts, not the garden."""
    from samcloud.dxf.levels import detect_levels

    step = max(1, len(xyz) // DETECT_POINTS)
    is_floor = codes == FLOOR_CODE if (codes == FLOOR_CODE).any() else np.ones(len(codes), bool)
    found = []
    for level in detect_levels(xyz[::step], codes[::step]):
        found.append((int(_cells(xyz[is_floor & (np.abs(xyz[:, 2] - level.floor_z) <= 0.15), :2], low, high).sum()), level))
    kept: list[Any] = []
    for area, level in sorted(found, key=lambda item: -item[0]):
        if area >= MIN_FLOOR_SHARE * max(item[0] for item in found) and all(
                abs(level.floor_z - other.floor_z) >= MIN_STOREY_M for other in kept):
            kept.append(level)
    parts = []
    for level in sorted(kept, key=lambda item: item.floor_z):
        top = level.floor_z + CUT_ABOVE_FLOOR_M
        if level.ceiling_z is not None:
            top = min(top, level.ceiling_z - 0.2)
        part = (xyz[:, 2] >= level.floor_z - 0.15) & (xyz[:, 2] <= top) & (codes != CEILING_CODE)
        roof = level.ceiling_z if level.ceiling_z is not None else level.floor_z + 3.0
        inside = np.isin(codes, (CEILING_CODE, FLOOR_CODE)) & (xyz[:, 2] >= level.floor_z - 0.3) & (xyz[:, 2] <= roof + 0.3)
        if inside.any():
            near = cv2.dilate(_cells(xyz[inside, :2], low, high), np.ones((5, 5), np.uint8)).astype(bool)
            index = np.floor((xyz[:, :2] - low) / _cell_size(low, high)).astype(np.int64)
            on_grid = ((index >= 0) & (index < near.shape[::-1])).all(axis=1)
            part &= on_grid
            part[part] = near[index[part, 1], index[part, 0]]
        if part.sum() >= 1000:
            parts.append(part)
    return parts


def _box(xy: np.ndarray, outside: float) -> tuple[np.ndarray, np.ndarray]:
    low, high = np.percentile(xy, outside, axis=0), np.percentile(xy, 100.0 - outside, axis=0)
    space = 0.03 * (high - low) + 1e-3
    return low - space, high + space


def _pixel(low: np.ndarray, high: np.ndarray, points: int) -> float:
    """As fine as the points allow: about two points per pixel."""
    extent = high - low
    return float(max(extent.max() / MAX_PX, math.sqrt(extent[0] * extent[1] / max(points, 1) * 2.0)))


def render_cloud(project_dir: Path, class_set: str | None, *, levels: bool = True) -> list[Picture]:
    """Top views from the classified cloud: every storey without its ceiling (``levels``) and / or the whole site."""
    folder = Path(project_dir) / "products" / "classified"
    path = next((p for p in (folder / "classified.ply", folder / "classified_raw.ply") if p.is_file()), None)
    if path is None:
        return []
    xyz, rgb, codes = _sample_cloud(path)
    near = _near(xyz)
    if not near.all():
        xyz, rgb, codes = xyz[near], rgb[near], codes[near]
    low, high = _box(xyz[:, :2], 0.2)
    pictures: list[Picture] = []
    if class_set != "outdoor" and levels:
        parts = _storeys(xyz, codes, low, high)
        if parts:
            together = np.logical_or.reduce(parts)
            box = _box(xyz[together, :2], 0.1)
            for number, part in enumerate(parts, start=1):
                picture = _draw(xyz[part], rgb[part], *box, _pixel(*box, int(part.sum())))
                picture.name = str(number)
                pictures.append(picture)
            pictures = _usable(pictures)
    if class_set in ("outdoor", "both") or not pictures:
        part = codes != CEILING_CODE if class_set == "indoor" else np.ones(len(xyz), bool)
        picture = _draw(xyz[part], rgb[part], low, high, _pixel(low, high, int(part.sum())))
        picture.kind = "level" if class_set == "indoor" else "site"
        pictures += _usable([picture])
    return pictures


# -------------------------------------------------------------------------------------- composition


def wall_angle(mask: np.ndarray) -> float:
    """Degrees (-45..45, counter-clockwise in the picture) that turn the main direction of the outline upright; 0 when
    the picture is upright already or has no clear direction."""
    size = 700 / max(mask.shape)
    small = cv2.resize(mask.astype(np.float32), None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(cv2.copyMakeBorder(small, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=0), (0, 0), 2.0)
    gx, gy = cv2.Sobel(small, cv2.CV_32F, 1, 0), cv2.Sobel(small, cv2.CV_32F, 0, 1)
    strength = np.hypot(gx, gy)
    strong = strength > 0.25 * strength.max()
    angle = np.degrees(np.arctan2(gy[strong], gx[strong])) % 90.0
    histogram, _ = np.histogram(angle, bins=180, range=(0, 90), weights=strength[strong])
    kernel = np.array([1, 2, 3, 4, 3, 2, 1], float)
    smooth = np.convolve(np.concatenate([histogram[-3:], histogram, histogram[:3]]), kernel / kernel.sum(), "valid")
    best = int(np.argmax(smooth))
    # turned only for a clear reason: a direction that stands out and clearly beats the present one
    if smooth[best] < 2.0 * smooth.mean() or smooth[best] < 1.3 * max(smooth[:3].max(), smooth[-3:].max()):
        return 0.0
    turn = (best + 0.5) / 2.0
    return turn - 90.0 if turn > 45.0 else turn


def _cut(picture: Picture, turn: float) -> np.ndarray | None:
    """The content of a picture on white, turned by ``turn`` degrees and brightened when it is dark."""
    x0, y0, x1, y1 = picture.box
    rgb, mask = picture.rgb[y0:y1, x0:x1], picture.mask[y0:y1, x0:x1]
    if turn:
        height, width = mask.shape
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), turn, 1.0)
        cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
        size = (math.ceil(height * sin + width * cos), math.ceil(height * cos + width * sin))
        matrix[:, 2] += (size[0] / 2 - width / 2, size[1] / 2 - height / 2)
        rgb = cv2.warpAffine(rgb, matrix, size, flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(mask.astype(np.uint8), matrix, size, flags=cv2.INTER_NEAREST).astype(bool)
        turned = Picture(rgb, mask)
        if not measure(turned):
            return None
        x0, y0, x1, y1 = turned.box
        rgb, mask = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    values = rgb.astype(np.float32) / 255.0
    middle = float(np.median(values[mask].mean(axis=1))) if mask.any() else 1.0
    if middle < 0.25:  # dark panoramas of a scan: lift the middle tones, keep black and white
        values = values ** max(0.45, math.log(0.35) / math.log(max(middle, 0.01)))
    values[~mask] = 1.0
    return (values * 255.0).round().astype(np.uint8)


def compose(pictures: list[Picture], labels: list[str], box_ratio: float, title_px: int = 34, other_scale: str = "") -> Any:
    """One PIL image of all pictures with their labels above. The storeys have one common scale, as large as the box
    (width / height) allows; a picture with another scale (surroundings, unknown pixel size) says so (``other_scale``)."""
    from PIL import Image, ImageDraw

    levels = [picture for picture in pictures if picture.kind == "level"]
    # all storeys turn together, by the direction of the largest one; a site stays north up
    turn = 0.0
    if levels:
        largest = max(levels, key=lambda p: p.area)
        x0, y0, x1, y1 = largest.box
        turn = wall_angle(largest.mask[y0:y1, x0:x1])
    same_scale = all(picture.pixel_m for picture in levels)
    finest = min((picture.pixel_m for picture in levels), default=1.0) if same_scale else 1.0
    cuts, zoom = [], []  # zoom: size of a pixel in units of the finest storey, None: a scale of its own
    for picture, label in zip(pictures, labels):
        level = picture.kind == "level"
        if (cut := _cut(picture, turn if level else 0.0)) is None:
            continue
        own = not (level and same_scale)
        cuts.append((cut, f"{label} {other_scale}".strip() if own and len(levels) else label))
        zoom.append(None if own else picture.pixel_m / finest)
    if not cuts:
        return None
    if len(cuts) == 1:
        return Image.fromarray(cuts[0][0], "RGB")
    width, height, gap = 2000, round(2000 / box_ratio), 40

    def scales(columns: int) -> list[float]:
        rows = math.ceil(len(cuts) / columns)
        cell = ((width - gap * (columns - 1)) / columns, (height - gap * (rows - 1)) / rows - title_px - 10)
        if cell[1] <= 0:
            return [0.0] * len(cuts)
        fits = [min(cell[0] / cut.shape[1], cell[1] / cut.shape[0]) for cut, _ in cuts]
        common = min((fit / z for fit, z in zip(fits, zoom) if z), default=0.0)
        return [common * z if z else fit for fit, z in zip(fits, zoom)]

    columns = max(range(1, len(cuts) + 1),
                  key=lambda n: sum(s * s * cut.shape[0] * cut.shape[1] for s, (cut, _) in zip(scales(n), cuts)))
    font = _font(title_px - 6)
    cell_width = (width - gap * (columns - 1)) // columns
    rows = []
    for start in range(0, len(cuts), columns):
        row = []
        for (cut, label), scale in list(zip(cuts, scales(columns)))[start:start + columns]:
            size = (max(1, int(cut.shape[1] * scale)), max(1, int(cut.shape[0] * scale)))
            row.append((Image.fromarray(cut, "RGB").resize(size, Image.Resampling.LANCZOS), label))
        rows.append(row)
    heights = [max(image.height for image, _ in row) + title_px + 10 for row in rows]
    sheet = Image.new("RGB", (width, sum(heights) + gap * (len(rows) - 1)), "white")
    draw, y = ImageDraw.Draw(sheet), 0
    for row, row_height in zip(rows, heights):
        for index, (image, label) in enumerate(row):
            x = index * (cell_width + gap)
            draw.text((x, y), label, fill="#0b0b0b", font=font)
            sheet.paste(image, (x, y + title_px + 10))
        y += row_height + gap
    return sheet


def _font(size: int) -> Any:
    from PIL import ImageFont

    try:
        import matplotlib

        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"), size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default(size)


def overview_image(project_dir: Path, class_set: str | None, level_label: Any, site_label: str, box_ratio: float,
                   other_scale: str = "") -> Any:
    """The finished overview (PIL image) or None when the project has neither an ortho nor a classified cloud with content."""
    scene, pictures = class_set, []
    try:
        scene = captured_scene(project_dir, class_set)
        pictures = select_pictures(project_dir, scene)
    except Exception as error:  # noqa: BLE001 - the cloud is the fallback of the orthophotos
        LOGGER.warning("overview: orthophotos not usable, drawing the cloud: %s", error)
    has_levels = any(picture.kind == "level" for picture in pictures)
    has_site = any(picture.kind == "site" for picture in pictures)
    if not pictures or scene == "both" and not (has_levels and has_site):
        try:
            drawn = render_cloud(project_dir, scene, levels=not has_levels)
            pictures += [p for p in drawn if not (has_levels if p.kind == "level" else has_site)]
            pictures.sort(key=lambda p: p.kind == "site")
        except Exception as error:  # noqa: BLE001 - an unreadable cloud leaves the camera map
            LOGGER.warning("overview: top view of the cloud not possible: %s", error)
    levels = [picture for picture in pictures if picture.kind == "level"]
    if len(levels) > MAX_LEVELS:
        largest = sorted(levels, key=lambda p: -p.area)[:MAX_LEVELS]
        pictures = [p for p in pictures if p.kind != "level" or any(p is q for q in largest)]
    if not pictures:
        return None
    return compose(pictures, [level_label(p.name) if p.kind == "level" else site_label for p in pictures],
                   box_ratio, other_scale=other_scale)
