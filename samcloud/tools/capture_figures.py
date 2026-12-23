# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Render the side-view figures of the capture guides (docs/capture/) from the published example projects.

    python -m samcloud.tools.capture_figures --projects-dir <projects> --output-dir assets [--only 360 drone phone]

Reads the classified clouds only; the projects are never modified. The section positions below belong to the three
example projects. The coloured passes are recommendations, not the recorded paths.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

FLOOR_CLASS, CEILING_CLASS = 4, 3  # scalar_class of the indoor class set
LOW, MIDDLE, HIGH = "#D55E00", "#0072B2", "#009E73"  # Okabe-Ito, distinguishable for colour-blind readers
SHARED = "#E69F00"
INK = "#222222"
MARKERS = {LOW: "o", MIDDLE: "s", HIGH: "^"}
DPI = 200  # 9 in wide = 1800 px; 9 pt text is 11 px at 800 px display width

# DJI Mavic 3 Enterprise wide camera: 5280 x 3956 px, 3.3 um pixels, 12.29 mm focal length
M3E_ACROSS, M3E_ALONG = 5280 * 3.3e-3 / 12.29, 3956 * 3.3e-3 / 12.29
DRONE_HEIGHTS = (50.0, 60.0)  # recommended first and second flight height above ground
# Typical 1x phone camera: 24 mm equivalent focal length, 4:3 photo, landscape
PHONE_ACROSS, PHONE_UP = (43.27 * side / 5 / 24 for side in (4, 3))


# ------------------------------------------------------------------------------------------ geometry


def overlap(step: float, distance: float, size_ratio: float) -> float:
    """Shared part of two parallel views ``step`` apart; ``size_ratio`` is sensor side / focal length."""
    return max(0.0, 1.0 - step / (distance * size_ratio))


def floor_and_ceiling(z: np.ndarray, classes: np.ndarray) -> tuple[float, float]:
    return float(np.median(z[classes == FLOOR_CLASS])), float(np.median(z[classes == CEILING_CLASS]))


# ------------------------------------------------------------------------------------------- reading


def read_indoor(project: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Cloud and colours in the wall-aligned plan frame, floor at 0; clear height."""
    from samcloud.engine.ply_io import read_classified_ply

    frame = json.loads((project / "products" / "ortho" / "level_1" / "ortho.json").read_text(encoding="utf-8"))["frame"]
    rotation, origin = np.array(frame["rotation"]), np.array(frame["origin"])
    points, colours, classes = read_classified_ply(project / "products" / "classified" / "classified.ply")
    points = (points - origin) @ rotation.T
    floor, ceiling = floor_and_ceiling(points[:, 2], classes)
    points[:, 2] -= floor
    print(f"{project.name}: clear height {ceiling - floor:.2f} m")
    return points, colours, ceiling - floor


def read_drone(project: Path, center: tuple[float, float], degrees: float, half: tuple[float, float]):
    """Points of a box around ``center`` (rotated by ``degrees``) in metres, read in chunks; (cloud, colours)."""
    from samcloud.engine.export_las import _ply_chunks, read_ply_header

    scale = json.loads((project / "products" / "georeference.json").read_text(encoding="utf-8"))["scale"]
    angle = math.radians(degrees)
    axes = np.array([[math.sin(angle), math.cos(angle)], [math.cos(angle), -math.sin(angle)]])  # along, across

    def local(x, y, z):
        plan = np.column_stack((x - center[0], y - center[1])) @ axes.T
        return np.column_stack((plan, z)) * scale

    path = project / "products" / "classified" / "classified_clipped.ply"
    offset, count = read_ply_header(path)
    kept, colours = [], []
    with path.open("rb") as handle:
        for chunk in _ply_chunks(handle, offset, count, 1_000_000):
            xyz = local(chunk["x"], chunk["y"], chunk["z"])
            inside = (np.abs(xyz[:, 0]) < half[0]) & (np.abs(xyz[:, 1]) < half[1])
            kept.append(xyz[inside].astype(np.float32))
            colours.append(np.column_stack((chunk["red"], chunk["green"], chunk["blue"]))[inside])
    return np.vstack(kept), np.vstack(colours)


# ------------------------------------------------------------------------------------------- drawing


def draw_points(ax, horizontal, vertical, depth, colours, box, per_metre, splat=1) -> None:
    """Orthographic image of the points (largest ``depth`` in front), empty pixels stay white."""
    left, right, bottom, top = box
    width, height = round((right - left) * per_metre), round((top - bottom) * per_metre)
    order = np.argsort(depth, kind="stable")
    column = ((horizontal[order] - left) * per_metre).astype(int)
    row = ((top - vertical[order]) * per_metre).astype(int)
    image = np.full((height, width, 3), 255, np.uint8)
    nearest = np.full((height, width), -1, np.int64)
    rank = np.arange(len(order))
    for dy in range(-splat, splat + 1):
        for dx in range(-splat, splat + 1):
            r, c = row + dy, column + dx
            ok = (r >= 0) & (r < height) & (c >= 0) & (c < width)
            np.maximum.at(nearest, (r[ok], c[ok]), rank[ok])
    filled = nearest >= 0
    image[filled] = colours[order][nearest[filled]]
    ax.imshow(image, extent=box, interpolation="antialiased", zorder=1, aspect="equal")


def label(ax, x, y, text, colour=INK, size=9.0, ha="center", va="center", **kwargs) -> None:
    ax.text(x, y, text, color=colour, fontsize=size, ha=ha, va=va, zorder=9, linespacing=1.05,
            path_effects=[effects.withStroke(linewidth=2.6, foreground="white")], **kwargs)


def dimension(ax, start, end, colour=INK) -> None:
    ax.annotate("", start, end, arrowprops=dict(arrowstyle="<->", color=colour, lw=1.1, shrinkA=0, shrinkB=0,
                                                 mutation_scale=7), zorder=8)


def arrow(ax, start, end, colour, **style) -> None:
    ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.6, shrinkA=0, shrinkB=0, **style),
                zorder=7)


def ruler(ax, x, top, minor, major, tick, digits=1) -> None:
    ax.plot([x, x], [0, top], color=INK, lw=1.1, zorder=6)
    for index in range(int(top / minor + 1e-6) + 1):
        value = index * minor
        big = index % round(major / minor) == 0
        ax.plot([x - tick * (1.0 if big else 0.5), x], [value, value], color=INK, lw=1.1 if big else 0.6, zorder=6)
        if big:
            label(ax, x - tick * 1.3, value, f"{value:.{digits}f}", size=8.5, ha="right")
    if top - int(top / major + 1e-6) * major > major * 0.7:  # name the room height unless it sits on a major tick
        label(ax, x - tick * 1.3, top, f"{top:.2f}", size=8.5, ha="right")


def scale_bar(ax, x, y, length, tick) -> None:
    ax.plot([x, x + length], [y, y], color=INK, lw=2.5, solid_capstyle="butt", zorder=6)
    for end in (x, x + length):
        ax.plot([end, end], [y - tick, y + tick], color=INK, lw=1.2, zorder=6)
    label(ax, x + length + tick * 2, y, f"{length:g} m", ha="left")


def pass_line(ax, start, end, height, colour, spacing, style="-") -> None:
    ax.plot([start, end], [height, height], color=colour, lw=1.6, ls=style, zorder=6)
    stations = np.arange(start, end + 1e-6, spacing)
    ax.plot(stations, np.full(len(stations), height), MARKERS[colour], color=colour, ms=4.5, mec="white", mew=0.5, zorder=7)
    arrow(ax, (end, height), (end + spacing * 0.8, height), colour, linestyle=style)


def view(ax, eye, targets, colour, alpha=0.16, clip: Rectangle | None = None, style="-") -> None:
    drawn = [ax.add_patch(Polygon([eye, *targets], closed=True, fc=colour, ec=colour, alpha=alpha, lw=0, zorder=4))]
    for target in targets:
        drawn += ax.plot([eye[0], target[0]], [eye[1], target[1]], color=colour, lw=1.0, ls=style, zorder=5)
    if clip is not None:
        for artist in drawn:
            artist.set_clip_path(clip)


def camera(ax, x, y, colour, size=8.0) -> None:
    ax.plot(x, y, MARKERS[colour], color=colour, ms=size, mec="white", mew=0.8, zorder=8)


def panels(extents: list[tuple[float, float, float, float]], titles: list[str]):
    """Stacked panels of the full figure width, each with its own true-to-scale extent."""
    width, title = 9.0, 0.3
    heights = [width * (top - bottom) / (right - left) for left, right, bottom, top in extents]
    total = sum(heights) + title * len(heights)
    figure = plt.figure(figsize=(width, total), dpi=DPI, facecolor="white")
    axes, y = [], total
    for extent, height, text in zip(extents, heights, titles):
        y -= title
        figure.text(0.012, (y + title * 0.42) / total, text, fontsize=10.5, fontweight="bold", color=INK, va="center")
        y -= height
        ax = figure.add_axes((0, y / total, 1, height / total))
        ax.set_axis_off()
        axes.append(ax)
    return figure, axes


def finish(figure, axes, extents, path: Path) -> None:
    from PIL import Image

    for ax, (left, right, bottom, top) in zip(axes, extents):
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)
    figure.canvas.draw()
    # an adaptive palette keeps the PNG small; a fresh image carries no metadata
    Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()).quantize(256).save(path, optimize=True)
    plt.close(figure)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")


# ------------------------------------------------------------------------------------------- figures


def figure_360(project: Path, output: Path) -> None:
    points, colours, room = read_indoor(project)
    near, far = 3.6, 2.1  # section 1.5 m thick along the longest wall of Living / Kitchen, seen towards that wall
    start, end = 3.42, 10.85
    inside = (points[:, 0] > far) & (points[:, 0] < near) & (points[:, 1] > start) & (points[:, 1] < end)
    p, c = points[inside], colours[inside]
    low, middle, high = 0.05, room / 2, room - 0.20
    extents = [(1.95, 12.55, -0.5, 2.8), (3.2, 9.0, -0.12, 2.62)]
    figure, (top, detail) = panels(extents, ["Heights: three passes through the living room",
                                             "Overlap: surfaces should be seen from neighbouring positions and from other passes"])
    for ax, per_metre in ((top, 170), (detail, 310)):
        draw_points(ax, p[:, 1], p[:, 2], p[:, 0], c, (start, end, -0.1, room + 0.1), per_metre)

    ax = top
    rows = ((HIGH, high, "HIGH", f"{high:.2f} m\n20 cm below ceiling"),
            (MIDDLE, middle, "MIDDLE", f"{middle:.2f} m\nhalf room height"), (LOW, low, "LOW", "0.05 m\n5 cm above floor"))
    for colour, height, name, text in rows:
        pass_line(ax, 4.0, 10.0, height, colour, 0.5)
        label(ax, 10.98, height + 0.03, name, colour, 9.5, "left", "bottom", fontweight="bold")
        label(ax, 10.98, height, text, colour, 8.5, "left", "top")
    for bottom, upper in ((low, middle), (middle, high)):
        arrow(ax, (7.0, bottom), (7.0, upper), INK, linestyle=(0, (4, 2)))
    label(ax, 7.08, 1.72, "connect the\npasses: 0.2 m/s", ha="left")
    ruler(ax, 2.65, room, 0.1, 0.5, 0.1)
    for bottom, upper, x, text, colour in ((0, low, 2.95, "5 cm", LOW), (0, middle, 3.2, f"{middle:.2f} m", MIDDLE),
                                           (high, room, 2.95, "20 cm", HIGH)):
        ax.plot([2.65, 3.3], [upper if colour != HIGH else bottom] * 2, color=colour, lw=0.7, ls=":", zorder=5)
        dimension(ax, (x, bottom), (x, upper), colour)
        if colour == MIDDLE:
            label(ax, x - 0.05, 0.7, text, colour, 8.5, rotation=90, ha="right")
        else:
            label(ax, x, -0.13 if colour == LOW else room + 0.12, text, colour, 8.5)
    label(ax, 6.0, room + 0.15, "ceiling")
    label(ax, 5.3, -0.17, "floor")
    label(ax, 4.15, 1.75, "window", ha="left")
    ax.plot([3.8, 4.1], [1.75, 1.75], color=INK, lw=0.9, zorder=6)
    label(ax, 5.4, 0.92, "table")
    label(ax, 9.3, 0.45, "base cabinet")
    label(ax, 9.95, 1.75, "cupboard", ha="right")
    ax.plot([10.0, 10.5], [1.75, 1.9], color=INK, lw=0.9, zorder=8)
    label(ax, 7.95, 0.75, "bar")
    scale_bar(ax, 8.6, -0.33, 1.0, 0.05)

    ax = detail
    for height, colour in ((low, LOW), (middle, MIDDLE), (high, HIGH)):
        ax.plot([3.9, 8.6], [height, height], color=colour, lw=0.8, ls=":", zorder=4)
    wall = [(3.72, 0.95), (3.72, 1.95)]  # window: seen by two neighbouring positions of the middle pass
    for x in (5.3, 5.8):
        view(ax, (x, middle), wall, MIDDLE)
        camera(ax, x, middle, MIDDLE)
    bar = [(7.42, 0.45), (7.42, 1.05)]  # bar: seen by all three passes
    for height, colour in ((low, LOW), (middle, MIDDLE), (high, HIGH)):
        view(ax, (6.75, height), bar, colour)
        camera(ax, 6.75, height, colour)
    for surface in (wall, bar):
        ax.plot(*zip(*surface), color=SHARED, lw=6, solid_capstyle="butt", zorder=6)
    dimension(ax, (5.3, middle - 0.13), (5.8, middle - 0.13))
    label(ax, 5.55, middle - 0.23, "0.5 m")
    label(ax, 3.82, 2.12, "shared surface:\nboth positions see it", ha="left")
    label(ax, 7.52, 1.35, "shared surface:\nall three passes see it", ha="left")
    label(ax, 6.9, high + 0.02, "high", HIGH, 9.5, "left")
    label(ax, 6.64, middle + 0.12, "middle", MIDDLE, 9.5, "right")
    label(ax, 6.64, low + 0.1, "low", LOW, 9.5, "right")
    finish(figure, (top, detail), extents, output / "capture_360_heights.png")


def figure_drone(project: Path, output: Path) -> None:
    points, colours = read_drone(project, (-67.0, -97.0), -8.0, (62.0, 9.0))
    beside = (np.abs(points[:, 0]) < 9) & (np.abs(points[:, 1]) < 9)
    ground = float(np.percentile(points[beside, 2], 5))  # terrain beside the house
    points[:, 2] -= ground
    ridge = float(np.percentile(points[(np.abs(points[:, 0]) < 2) & (np.abs(points[:, 1]) < 4), 2], 99))
    print(f"{project.name}: ridge {ridge:.1f} m above ground")
    first, second = DRONE_HEIGHTS
    styles = {first: "-", second: (0, (4, 2))}  # line style = height, colour = view
    along = {height: height * M3E_ALONG for height in DRONE_HEIGHTS}
    across = {height: height * M3E_ACROSS for height in DRONE_HEIGHTS}
    step = {height: 0.2 * along[height] for height in DRONE_HEIGHTS}
    ridge_overlap = overlap(step[first], first - ridge, M3E_ALONG)
    for height in DRONE_HEIGHTS:
        print(f"  {height:.0f} m: footprint {across[height]:.1f} x {along[height]:.1f} m, photo spacing {step[height]:.1f} m, "
              f"line spacing {0.3 * across[height]:.1f} m, GSD {height * 3.3e-1 / 12.29:.2f} cm")
    print(f"  front overlap at the ridge from {first:.0f} m: {ridge_overlap:.0%}")
    extents = [(-76, 70, -9, 71), (-76, 70, -11, 71)]
    figure, axes = panels(extents, ["Heights: nadir and oblique at two heights",
                                    "Overlap: between consecutive photos, and between the two heights"])

    def cloud(ax, left, right, shift=0.0) -> None:
        keep = (points[:, 0] > left) & (points[:, 0] < right)
        draw_points(ax, points[keep, 0] + shift, points[keep, 2], -points[keep, 1], colours[keep],
                    (left + shift, right + shift, -3, 20), 12.3)

    for ax in axes:
        ruler(ax, -69, 65, 5, 10, 1.6, 0)
        label(ax, -75, -6, "metres above ground", size=8.5, ha="left")
        scale_bar(ax, 52, -9 if ax is axes[1] else -6, 10, 0.7)

    ax = axes[0]
    cloud(ax, -58.0, 42.0)
    turn = np.radians(np.linspace(-45, 0, 20))
    # oblique: the first ray hits the facade, the second the roof; nadir on the right
    for height, hit in ((first, (-6.0, 5.0)), (second, (2.0, 10.0))):
        eye = hit[0] - (height - hit[1])
        pass_line(ax, eye, eye + 2 * step[height], height, LOW, step[height], styles[height])
        arrow(ax, (eye, height), hit, LOW, linestyle=styles[height])
        ax.plot(eye + 5.5 * np.cos(turn), height + 5.5 * np.sin(turn), color=LOW, lw=1.2, zorder=6)
        label(ax, eye + 6.3, height - 3.2, "45°", LOW, 9, "left")
        pass_line(ax, 0, 3 * step[first], height, MIDDLE, step[height], styles[height])
        for x in np.arange(0, 3 * step[first] + 0.1, step[height]):
            arrow(ax, (x, height - 1), (x, height - 6.5), MIDDLE, linestyle=styles[height])
    label(ax, -50, 67, "OBLIQUE, camera 45°, four directions", LOW, 9.5, "left", fontweight="bold")
    label(ax, 0, 67, "NADIR, camera straight down", MIDDLE, 9.5, "left", fontweight="bold")
    dimension(ax, (-7, first), (-7, second))
    label(ax, -8, (first + second) / 2, f"{second - first:.0f} m", ha="right")
    for height, name, text in ((second, "HEIGHT 2: 60 m", "+10 to 20 %\n(dashed lines)"), (first, "HEIGHT 1: 50 m", "(solid lines)")):
        label(ax, 44.5, height + 0.5, name, size=9.5, ha="left", va="center", fontweight="bold")
        label(ax, 44.5, height - 1.4, text, size=8.5, ha="left", va="top")
    facade = -5.0
    orbit, base, upper = facade - 12, ridge / 2, ridge + 5
    ax.plot([orbit, orbit], [base, upper], color=HIGH, lw=1.6, zorder=6)
    slope = math.tan(math.radians(20))
    for height in (base, (base + upper) / 2, upper):
        camera(ax, orbit, height, HIGH, 6)
        arrow(ax, (orbit, height), (facade, height - 12 * slope), HIGH)
    dimension(ax, (orbit, -3), (facade, -3), HIGH)
    label(ax, (orbit + facade) / 2, -5.5, "12 m", HIGH, 9)
    label(ax, 12, 33, "LOW ORBIT (optional)", HIGH, 9.5, fontweight="bold", ha="left")
    label(ax, 12, 27, f"{base:.0f} to {upper:.0f} m high, 10 to 15 m\nfrom the facade, camera\n15 to 30° down", HIGH, 8.5, ha="left")
    dimension(ax, (8, 0), (8, ridge))
    label(ax, 6.5, ridge + 6.5, f"ridge {ridge:.1f} m", size=8.5)

    ax = axes[1]
    pair, both = -32.0, 36.0  # the same section twice: consecutive photos, and one position at both heights
    for shift in (pair, both):
        cloud(ax, -32.5, 32.5, shift)
    eyes = (pair - step[first] / 2, pair + step[first] / 2)
    for x in eyes:
        view(ax, (x, first), [(x - along[first] / 2, 0), (x + along[first] / 2, 0)], MIDDLE, 0.13)
        camera(ax, x, first, MIDDLE)
    shared = [(eyes[1] - along[first] / 2, 0), (eyes[0] + along[first] / 2, 0)]
    apex = first - step[first] / M3E_ALONG  # the inner edges of the two views cross here
    ax.add_patch(Polygon([(pair, apex), *shared], closed=True, fc=SHARED, alpha=0.30, lw=0, zorder=4))
    ax.plot(*zip(*shared), color=SHARED, lw=6, solid_capstyle="butt", zorder=6)
    dimension(ax, (eyes[0], first + 2), (eyes[1], first + 2))
    label(ax, pair, first + 4.3, f"{step[first]:.1f} m to the next photo")
    label(ax, pair, 24, "80 % front\noverlap", size=10.5, fontweight="bold")
    label(ax, pair, -5, f"one photo at 50 m covers {along[first]:.1f} m", size=8.5)

    inner = [(both - along[first] / 2, 0), (both + along[first] / 2, 0)]
    outer = [(both - along[second] / 2, 0), (both + along[second] / 2, 0)]
    view(ax, (both, second), outer, MIDDLE, 0.13, style=styles[second])
    view(ax, (both, first), inner, MIDDLE, 0.0)
    ax.add_patch(Polygon([(both, first), *inner], closed=True, fc=SHARED, alpha=0.30, lw=0, zorder=4))
    ax.plot(*zip(*inner), color=SHARED, lw=6, solid_capstyle="butt", zorder=6)
    for height, name in ((first, "height 1: 50 m"), (second, "height 2: 60 m")):
        camera(ax, both, height, MIDDLE)
        label(ax, both + 7, height + 1, name, ha="left")
    label(ax, both, 24, "seen from\nboth heights", size=10.5, fontweight="bold")
    label(ax, both, -5, f"covers {along[first]:.1f} m from 50 m, {along[second]:.1f} m from 60 m", size=8.5)
    label(ax, -14, 60, f"70 % side overlap (into the page):\nnext line {0.3 * across[first]:.1f} m away at 50 m,\n"
          f"{0.3 * across[second]:.1f} m away at 60 m", ha="left", size=8.5)
    label(ax, -14, 46, f"at the ridge ({ridge:.1f} m) only\n{100 * ridge_overlap:.0f} % front overlap from 50 m", ha="left", size=8.5)
    finish(figure, axes, extents, output / "capture_drone_side.png")


def figure_phone(project: Path, output: Path) -> None:
    points, colours, room = read_indoor(project)
    near, far = 3.30, 1.90  # section towards the headboard wall; the window wall is on the right
    start, end = -1.20, 3.62
    window = 3.53
    low, middle, high = 0.4, 1.4, room - 0.25
    distance = 1.5
    eye = window - distance
    extents = [(-2.35, 6.1, -0.5, 2.75), (-2.35, 6.1, 1.62, 5.75)]
    figure, (top, plan) = panels(extents, ["Heights: three passes, 1.5 m from the wall",
                                           "Overlap: three consecutive positions seen from above"])
    inside = (points[:, 0] > far) & (points[:, 0] < near) & (points[:, 1] > start) & (points[:, 1] < end)
    p = points[inside]
    draw_points(top, p[:, 1], p[:, 2], p[:, 0], colours[inside], (start, end, -0.1, room + 0.1), 210)

    ax = top
    clip = ax.add_patch(Rectangle((start, 0), end - start, room, fill=False, lw=0))
    half = math.atan(PHONE_UP / 2)
    spans = []
    for colour, height, tilt, name, text in ((HIGH, high, -10, "HIGH", f"{high:.2f} m, slightly down\n25 cm below ceiling"),
                                             (MIDDLE, middle, 0, "MIDDLE", "1.40 m, level"),
                                             (LOW, low, 10, "LOW", "0.40 m, slightly up")):
        ax.plot([-1.0, eye], [height, height], color=colour, lw=1.4, zorder=6)
        edges = [height + distance * math.tan(math.radians(tilt) + sign * half) for sign in (-1, 1)]
        spans.append((max(edges[0], 0.0), min(edges[1], room)))
        view(ax, (eye, height), [(window, value) for value in edges], colour, 0.12, clip)
        camera(ax, eye, height, colour)
        label(ax, 3.98, height + 0.03, name, colour, 9.5, "left", "bottom", fontweight="bold")
        label(ax, 3.98, height, text, colour, 8.5, "left", "top")
    for x, (first, second) in ((window + 0.13, (spans[0], spans[1])), (window + 0.27, (spans[1], spans[2]))):
        shared = max(first[0], second[0]), min(first[1], second[1])
        ax.plot([x, x], shared, color=SHARED, lw=6, solid_capstyle="butt", zorder=6)
        print(f"  shared wall band: {shared[0]:.2f} to {shared[1]:.2f} m")
    label(ax, 3.98, 0.93, "orange: wall seen\nfrom two heights", ha="left", size=8.5)
    ruler(ax, -1.65, room, 0.1, 0.5, 0.08)
    dimension(ax, (eye, -0.17), (window, -0.17))
    label(ax, (eye + window) / 2, -0.29, "1.5 m to the wall")
    label(ax, 0.1, room + 0.14, "ceiling")
    label(ax, 1.75, -0.12, "floor")
    label(ax, 0.2, 0.52, "bed")
    label(ax, 2.95, 0.18, "dresser")
    label(ax, 3.5, room + 0.14, "window wall")
    scale_bar(ax, -1.0, -0.33, 1.0, 0.04)

    # Plan view: x to the right, the window wall at the top.
    ax = plan
    shift = -2.2  # places the 4 m wide room in the panel
    below = (points[:, 2] < 1.75) & (points[:, 0] > 1.85) & (points[:, 0] < 5.45) & (points[:, 1] > 0.0) & (points[:, 1] < 3.75)
    q = points[below]
    lift = 1.95  # panel offset of the plan's y axis
    draw_points(ax, q[:, 0] + shift, q[:, 1] + lift, q[:, 2], colours[below], (1.85 + shift, 5.45 + shift, lift, 3.75 + lift), 210)
    wall_y, eye_y, step = window + lift, eye + lift, 0.3
    across = distance * PHONE_ACROSS
    centres = [3.35 + shift + index * step for index in range(3)]
    for x in centres:
        view(ax, (x, eye_y), [(x - across / 2, wall_y), (x + across / 2, wall_y)], MIDDLE, 0.10)
        camera(ax, x, eye_y, MIDDLE)
    shared = (centres[1] - across / 2, centres[0] + across / 2)
    apex = eye_y + step / PHONE_ACROSS
    ax.add_patch(Polygon([((centres[0] + centres[1]) / 2, apex), (shared[0], wall_y), (shared[1], wall_y)], closed=True,
                         fc=SHARED, alpha=0.30, lw=0, zorder=4))
    ax.plot(shared, (wall_y, wall_y), color=SHARED, lw=6, solid_capstyle="butt", zorder=6)
    share = overlap(step, distance, PHONE_ACROSS)
    print(f"  step 0.20 / 0.30 m at 1.5 m: overlap {overlap(0.2, distance, PHONE_ACROSS):.0%} / {share:.0%}; "
          f"80 / 70 % would be {0.2 * across:.2f} / {0.3 * across:.2f} m")
    dimension(ax, (centres[0], eye_y - 0.14), (centres[1], eye_y - 0.14))
    label(ax, centres[1], eye_y - 0.29, "30 cm per photo, move sideways")
    arrow(ax, (centres[2] + 0.12, eye_y), (centres[2] + 0.55, eye_y), MIDDLE)
    label(ax, (centres[0] + centres[1]) / 2, wall_y - 0.42, f"{100 * share:.0f} % shared\nby two photos", size=10.5, fontweight="bold")
    label(ax, 2.35 + shift, lift + 0.5, "bed")
    dimension(ax, (1.6 + shift, eye_y), (1.6 + shift, wall_y))
    label(ax, 1.53 + shift, (eye_y + wall_y) / 2, "1.5 m", ha="right")
    label(ax, 3.45, wall_y, "window wall", ha="left")
    label(ax, 3.45, 4.75, f"minimum overlap:\n80 % = {20 * across:.0f} cm per photo\n70 % = {30 * across:.0f} cm per photo", ha="left", size=8.5)
    label(ax, 3.45, 3.95, "field of view 72°\n(1x camera, 24 mm\nequivalent, landscape)", ha="left", size=8.5)
    scale_bar(ax, 3.45, 2.1, 1.0, 0.04)
    finish(figure, (top, plan), extents, output / "capture_phone_heights.png")


FIGURES = {"360": (figure_360, "test_home_v13_tag"), "drone": (figure_drone, "drohne_v7_quartier"),
           "phone": (figure_phone, "test_handy_video_1tag_v2")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--projects-dir", type=Path, required=True, help="folder that holds the example projects")
    parser.add_argument("--output-dir", type=Path, required=True, help="folder for the PNG files")
    parser.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES))
    args = parser.parse_args()
    for key in args.only:
        render, name = FIGURES[key]
        render(args.projects_dir / name, args.output_dir)


if __name__ == "__main__":
    main()
