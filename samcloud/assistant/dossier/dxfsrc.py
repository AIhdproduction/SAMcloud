# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The linework of the last DXF export as plain segments (domain metres) for the dossiers.

The DXF is read once per file version with ezdxf (cached): LINE, LWPOLYLINE / POLYLINE (bulges approximated), ARC,
CIRCLE, block INSERTs (their virtual entities) and TEXT / MTEXT.  Hatches are skipped.  The adapter maps the DXF
coordinates to the domain frame (indoor: plan units / units_per_metre; outdoor: LV95 minus the origin offset).
"""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

LOGGER = logging.getLogger(__name__)

ARC_SEGMENTS = 16
MAX_ENTITIES = 400_000
_CACHE: "OrderedDict[tuple[str, int, int], DxfLinework]" = OrderedDict()
_LOCK = threading.Lock()
_CACHE_SIZE = 4


@dataclass
class DxfLinework:
    segments: np.ndarray  # (N, 2, 2) file coordinates
    layers: np.ndarray  # (N,) layer index
    layer_names: list[str]
    texts: list[tuple[float, float, str, str]]  # x, y, text, layer (file coordinates)
    path: str = ""

    def mapped(self, transform: Callable[[np.ndarray], np.ndarray]) -> "DxfLinework":
        texts = self.texts
        segments = transform(self.segments.reshape(-1, 2)).reshape(-1, 2, 2) if len(self.segments) else self.segments
        if texts:
            xy = transform(np.asarray([[t[0], t[1]] for t in texts], dtype=float))
            texts = [(float(p[0]), float(p[1]), t[2], t[3]) for p, t in zip(xy, texts)]
        return DxfLinework(segments, self.layers, self.layer_names, texts, self.path)

    def crop(self, x0: float, y0: float, x1: float, y1: float) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float, str, str]]]:
        """Segments (and their layer index) with a bounding box touching the window, texts inside it."""
        if len(self.segments):
            lo, hi = self.segments.min(axis=1), self.segments.max(axis=1)
            keep = (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)
            segments, layers = self.segments[keep], self.layers[keep]
        else:
            segments, layers = self.segments, self.layers
        texts = [t for t in self.texts if x0 <= t[0] <= x1 and y0 <= t[1] <= y1]
        return segments, layers, texts


def _arc_points(cx: float, cy: float, r: float, start: float, end: float) -> list[tuple[float, float]]:
    if end < start:
        end += 360.0
    count = max(2, int(ARC_SEGMENTS * (end - start) / 360.0) + 1)
    return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a)))
            for a in np.linspace(start, end, count)]


def _polyline(points: list[tuple[float, float]], closed: bool) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    pairs = list(zip(points[:-1], points[1:]))
    if closed and len(points) > 2:
        pairs.append((points[-1], points[0]))
    return pairs


def _entity_segments(entity: Any, out: list, layers: list, texts: list, layer_index: Callable[[str], int], depth: int = 0) -> None:
    kind = entity.dxftype()
    layer = str(getattr(entity.dxf, "layer", "0"))
    try:
        if kind == "LINE":
            a, b = entity.dxf.start, entity.dxf.end
            out.append(((a[0], a[1]), (b[0], b[1])))
            layers.append(layer_index(layer))
        elif kind == "LWPOLYLINE":
            from ezdxf.math import bulge_to_arc

            raw = list(entity.get_points("xyb"))
            points: list[tuple[float, float]] = []
            closed = bool(entity.closed)
            count = len(raw)
            for index, (x, y, bulge) in enumerate(raw):
                points.append((float(x), float(y)))
                nxt = raw[(index + 1) % count] if (index + 1 < count or closed) else None
                if bulge and nxt is not None:
                    centre, start, end, radius = bulge_to_arc((x, y), (nxt[0], nxt[1]), bulge)
                    arc = _arc_points(centre[0], centre[1], radius, math.degrees(start), math.degrees(end))
                    if bulge < 0:
                        arc = arc[::-1]
                    points.extend(arc[1:-1])
            for pair in _polyline(points, closed):
                out.append(pair)
                layers.append(layer_index(layer))
        elif kind == "POLYLINE":
            points = [(float(v.dxf.location[0]), float(v.dxf.location[1])) for v in entity.vertices]
            for pair in _polyline(points, bool(entity.is_closed)):
                out.append(pair)
                layers.append(layer_index(layer))
        elif kind == "ARC":
            c = entity.dxf.center
            points = _arc_points(c[0], c[1], float(entity.dxf.radius), float(entity.dxf.start_angle), float(entity.dxf.end_angle))
            for pair in _polyline(points, False):
                out.append(pair)
                layers.append(layer_index(layer))
        elif kind == "CIRCLE":
            c = entity.dxf.center
            points = _arc_points(c[0], c[1], float(entity.dxf.radius), 0.0, 359.9)
            for pair in _polyline(points, True):
                out.append(pair)
                layers.append(layer_index(layer))
        elif kind in ("TEXT", "MTEXT"):
            point = entity.dxf.insert
            text = entity.plain_text() if kind == "MTEXT" else str(entity.dxf.text)
            texts.append((float(point[0]), float(point[1]), " ".join(str(text).split())[:80], layer))
        elif kind == "INSERT" and depth < 3:
            for attrib in getattr(entity, "attribs", None) or []:  # visible block labels (tree KRONE / STAMM / HOEHE, manhole Z_DECKEL)
                text = " ".join(str(attrib.dxf.text).split())
                if text and not attrib.is_invisible:
                    point = attrib.dxf.insert
                    texts.append((float(point[0]), float(point[1]), text[:80], layer))
            for child in entity.virtual_entities():
                if not getattr(child.dxf, "layer", None) or child.dxf.layer == "0":
                    child.dxf.layer = layer
                _entity_segments(child, out, layers, texts, layer_index, depth + 1)
    except Exception:  # noqa: BLE001 - one odd entity does not stop the dossier
        return


def load_linework(path: Path | str | None) -> DxfLinework | None:
    """The cached linework of a DXF file; None when there is none or it cannot be read."""
    if path is None:
        return None
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit
    try:
        import ezdxf

        document = ezdxf.readfile(str(path))
    except Exception as error:  # noqa: BLE001 - no DXF part in the dossier
        LOGGER.info("dossier: DXF %s unreadable (%s)", path.name, error)
        return None
    names: list[str] = []
    index: dict[str, int] = {}

    def layer_index(name: str) -> int:
        if name not in index:
            index[name] = len(names)
            names.append(name)
        return index[name]

    segments: list = []
    layers: list = []
    texts: list = []
    for count, entity in enumerate(document.modelspace()):
        if count >= MAX_ENTITIES:
            break
        _entity_segments(entity, segments, layers, texts, layer_index)
    linework = DxfLinework(np.asarray(segments, dtype=float).reshape(-1, 2, 2), np.asarray(layers, dtype=np.int64),
                           names, texts, str(path))
    with _LOCK:
        _CACHE[key] = linework
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    return linework


def point_segment_distance(points: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Distance of every point (P, 2) to the nearest of the segments (S, 2, 2); inf without segments."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(segments):
        return np.full(len(points), np.inf)
    a, b = segments[:, 0], segments[:, 1]
    ab = b - a
    denom = np.maximum((ab ** 2).sum(axis=1), 1e-12)
    best = np.full(len(points), np.inf)
    for start in range(0, len(points), 512):
        p = points[start:start + 512, None, :]
        t = np.clip(((p - a) * ab).sum(axis=2) / denom, 0.0, 1.0)
        closest = a + ab * t[..., None]
        best[start:start + 512] = np.sqrt(((p - closest) ** 2).sum(axis=2)).min(axis=1)
    return best


__all__ = ["DxfLinework", "load_linework", "point_segment_distance"]
