# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The two pictures of a dossier: top view and section (matplotlib, Agg, PNG).

* ``top.png``: the points around the item from above (coloured by class, only the item's height band), the item outline
  (magenta), its neighbours (grey), the DXF linework of the last export (blue) and the 3D lines near it (orange);
* ``side.png``: a section across the item through its centre (walls: across the wall with floor and ceiling; furniture
  and buildings: across the shorter side), the points of the band coloured by class, the item's modelled profile
  (magenta box) and the 3D lines crossing the band (orange dots).

Pictures are small (about 30-90 KB each, 520 px); north is up, axes in metres of the domain frame.
"""

from __future__ import annotations

import io
import logging
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

PIXELS = 520
DPI = 100
MAX_POINTS = 30000
MAGENTA = (0.85, 0.0, 0.85)
DXF_BLUE = (0.05, 0.25, 0.95)
LINE_ORANGE = (1.0, 0.5, 0.0)


def _figure() -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure

    figure = Figure(figsize=(PIXELS / DPI, PIXELS / DPI), dpi=DPI)
    axes = figure.add_axes((0.10, 0.08, 0.86, 0.84))
    return figure, axes


def _png(figure: Any) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=DPI)
    data = buffer.getvalue()
    try:  # palette PNG: about a third of the size, same look
        from PIL import Image

        image = Image.open(io.BytesIO(data)).convert("RGB").quantize(colors=96, method=Image.Quantize.MEDIANCUT)
        out = io.BytesIO()
        image.save(out, format="PNG", optimize=True)
        if out.tell() < len(data):
            data = out.getvalue()
    except Exception:  # noqa: BLE001 - the plain PNG is fine
        pass
    return data


def _subsample(xyz: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(xyz) <= MAX_POINTS:
        return xyz, codes
    index = np.random.default_rng(0).choice(len(xyz), MAX_POINTS, replace=False)
    return xyz[index], codes[index]


def _legend(axes: Any, adapter: Any, codes: np.ndarray) -> None:
    from matplotlib.lines import Line2D

    if not len(codes):
        return
    values, counts = np.unique(codes, return_counts=True)
    order = np.argsort(-counts)[:6]
    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=5, color=adapter.colour(int(values[i])),
                      label=adapter.class_name(int(values[i]))) for i in order]
    axes.legend(handles=handles, loc="upper right", fontsize=6, framealpha=0.7, markerscale=0.9)


def top_view(adapter: Any, item: Any, neighbours: list[Any], linework: Any, title: str) -> bytes:
    """PNG of the top view (see the module doc)."""
    figure, axes = _figure()
    x0, y0, x1, y1 = item.bounds
    margin = adapter.margin_m
    side = max(x1 - x0, y1 - y0) + 2 * margin
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    wx0, wx1, wy0, wy1 = cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2
    z0, z1 = (None, None)
    if item.z is not None:
        z0, z1 = item.z[0] - 0.05, item.z[1] + 0.05
        if adapter.kind == "indoor" and item.kind in ("wall", "room"):
            z0, z1 = 0.3, max(0.6, item.z[1] - 0.15)  # above the floor, below the ceiling: the walls in plan
    xyz, codes = adapter.points(wx0, wx1, wy0, wy1, z0, z1)
    xyz, codes = _subsample(xyz, codes)
    if len(xyz):
        colours = np.asarray([adapter.colour(int(c)) for c in codes])
        axes.scatter(xyz[:, 0], xyz[:, 1], s=0.6, c=colours, marker=".", linewidths=0, rasterized=True)
    for other in neighbours:
        ring = np.vstack([other.ring, other.ring[:1]])
        axes.plot(ring[:, 0], ring[:, 1], color=(0.45, 0.45, 0.45), linewidth=0.7)
    if linework is not None:
        segments, _layers, texts = linework.crop(wx0, wy0, wx1, wy1)
        if len(segments):
            from matplotlib.collections import LineCollection

            axes.add_collection(LineCollection(segments, colors=[DXF_BLUE], linewidths=0.6, linestyles="dashed", alpha=0.9))
        for x, y, text, _layer in texts[:12]:
            axes.text(x, y, text, fontsize=5, color=DXF_BLUE, clip_on=True)
    lines = adapter.lines()
    if lines:
        ends = np.asarray(lines["endpoints"], float)
        lo, hi = ends[:, :, :2].min(axis=1), ends[:, :, :2].max(axis=1)
        keep = (hi[:, 0] >= wx0) & (lo[:, 0] <= wx1) & (hi[:, 1] >= wy0) & (lo[:, 1] <= wy1)
        if z0 is not None:
            keep &= (ends[:, :, 2].max(axis=1) >= z0 - 0.3) & (ends[:, :, 2].min(axis=1) <= z1 + 0.3)
        lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        keep &= lengths >= 0.3
        if keep.any():
            import shapely
            from matplotlib.collections import LineCollection

            index = np.flatnonzero(keep)
            near = shapely.distance(item.polygon(), shapely.linestrings(ends[index][:, :, :2])) <= adapter.near_m * 1.5
            index = index[near]
            index = index[np.argsort(-lengths[index])][:60]  # the longest lines near the item, not every edge in the window
            if len(index):
                axes.add_collection(LineCollection(ends[index][:, :, :2], colors=[LINE_ORANGE], linewidths=0.8, alpha=0.8))
    ring = np.vstack([item.ring, item.ring[:1]])
    axes.plot(ring[:, 0], ring[:, 1], color=MAGENTA, linewidth=1.8)
    if item.axis is not None and item.kind in ("wall", "fence", "site_wall", "curb"):
        axes.plot(item.axis[:, 0], item.axis[:, 1], color=MAGENTA, linewidth=0.6, linestyle=":")
    axes.set_xlim(wx0, wx1)
    axes.set_ylim(wy0, wy1)
    axes.set_aspect("equal")
    axes.tick_params(labelsize=6)
    axes.set_title(title, fontsize=8)
    _legend(axes, adapter, codes)
    axes.text(0.01, 0.01, "magenta = model, blue dashed = DXF, orange = 3D lines, grey = neighbours", transform=axes.transAxes,
              fontsize=5.5, color=(0.2, 0.2, 0.2))
    return _png(figure)


def section_axis(item: Any) -> tuple[np.ndarray, np.ndarray, float] | None:
    """(centre, cut direction = across the item, half length of the cut) of the section."""
    main = item.main_axis
    if main is None:
        return None
    p0, u, length = main
    centre = p0 + u * length / 2.0
    if item.kind in ("wall", "fence", "site_wall", "curb", "opening"):
        across = np.asarray((-u[1], u[0]))
    else:  # furniture / building: cut across the shorter side (the profile along the long axis is in the top view)
        across = np.asarray((-u[1], u[0]))
    return centre, across, length / 2.0


def section_view(adapter: Any, item: Any, title: str) -> bytes | None:
    """PNG of the section across the item (see the module doc); None when the item has no axis."""
    cut = section_axis(item)
    if cut is None:
        return None
    centre, across, half_length = cut
    along = np.asarray((across[1], -across[0]))
    x0, y0, x1, y1 = item.bounds
    depth = max(x1 - x0, y1 - y0) / 2.0 + adapter.margin_m * (2.0 if adapter.kind == "indoor" else 1.0)
    band = adapter.section_half_m
    corners = np.asarray([centre + across * s + along * t for s in (-depth, depth) for t in (-band, band)])
    xyz, codes = adapter.points(float(corners[:, 0].min()), float(corners[:, 0].max()),
                                float(corners[:, 1].min()), float(corners[:, 1].max()))
    figure, axes = _figure()
    if len(xyz):
        rel = xyz[:, :2] - centre
        s, t = rel @ across, rel @ along
        keep = (np.abs(t) <= band) & (np.abs(s) <= depth)
        xyz, codes, s = xyz[keep], codes[keep], s[keep]
        xyz, codes_s = _subsample(np.column_stack([s, xyz[:, 2], xyz[:, 2]]), codes)
        if len(xyz):
            colours = np.asarray([adapter.colour(int(c)) for c in codes_s])
            axes.scatter(xyz[:, 0], xyz[:, 1], s=1.2, c=colours, marker=".", linewidths=0, rasterized=True)
        codes = codes_s
    polygon = item.polygon()
    ring = np.asarray(item.ring, float)
    offsets = (ring - centre) @ across
    if item.z is not None:
        zlo, zhi = item.z
        axes.add_patch(_rectangle(float(offsets.min()), zlo, float(offsets.max() - offsets.min()), zhi - zlo))
    storey = adapter.storey()
    if storey is not None:
        for level in storey:
            axes.axhline(level, color=(0.3, 0.3, 0.3), linewidth=0.5, linestyle="--")
    lines = adapter.lines()
    if lines:
        ends = np.asarray(lines["endpoints"], float)
        mids = ends.mean(axis=1)
        rel = mids[:, :2] - centre
        s, t = rel @ across, rel @ along
        vec = ends[:, 1, :2] - ends[:, 0, :2]
        lengths = np.linalg.norm(vec, axis=1)
        crossing = (np.abs(s) <= depth) & (np.abs(t) <= max(band, 0.5 * lengths.max(initial=0)))
        if crossing.any():
            # a line crosses the cut when its ends lie on both sides of the cut plane (or it is short and near)
            ta = (ends[:, 0, :2] - centre) @ along
            tb = (ends[:, 1, :2] - centre) @ along
            hit = crossing & ((np.sign(ta) != np.sign(tb)) | (np.minimum(np.abs(ta), np.abs(tb)) <= band))
            if hit.any():
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = np.where(np.abs(tb - ta) > 1e-9, -ta / (tb - ta), 0.5)
                w = np.clip(w, 0.0, 1.0)
                points = ends[:, 0] + (ends[:, 1] - ends[:, 0]) * w[:, None]
                ps = (points[:, :2] - centre) @ across
                axes.scatter(ps[hit], points[hit, 2], s=14, color=LINE_ORANGE, marker="x", linewidths=1.0)
    axes.set_xlim(-depth, depth)
    if item.z is not None:
        low = min(item.z[0], storey[0] if storey else item.z[0]) - 0.3
        high = max(item.z[1], storey[1] if storey else item.z[1]) + 0.3
        if adapter.kind == "outdoor" and len(xyz):
            low = min(low, float(np.percentile(xyz[:, 1], 1)) - 0.3)
            high = max(high, float(np.percentile(xyz[:, 1], 99.5)) + 0.3)
        axes.set_ylim(low, high)
    axes.set_aspect("equal" if adapter.kind == "indoor" else "auto")
    axes.tick_params(labelsize=6)
    axes.set_xlabel("across the object (m)", fontsize=6)
    axes.set_ylabel("height (m)", fontsize=6)
    axes.set_title(title, fontsize=8)
    _legend(axes, adapter, codes)
    del polygon
    return _png(figure)


def _rectangle(x: float, y: float, width: float, height: float) -> Any:
    from matplotlib.patches import Rectangle

    return Rectangle((x, y), max(width, 1e-3), max(height, 1e-3), fill=False, edgecolor=MAGENTA, linewidth=1.6)


__all__ = ["section_view", "top_view"]
