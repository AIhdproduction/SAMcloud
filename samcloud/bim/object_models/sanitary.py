# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Sanitary fixtures fitted in metres, with the wall behind the fixture at positive Y."""

from __future__ import annotations

import math
from functools import wraps

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box as rectangle

from samcloud.bim.furniture_recon.geometry import ItemFrame, Solid, box, cylinder, extrusion, taper


def wall_angle(footprint, walls, angle, *, square=False):
    """Choose a measured wall face compatible with the observed width and depth."""
    centre = footprint.centroid
    choices = []
    for line in walls:
        for a, b in zip(line.coords, list(line.coords)[1:]):
            dx, dy = np.subtract(b, a)[:2]
            if math.hypot(dx, dy) < 1e-6:
                continue
            yaw = math.atan2(dy, dx)
            if not square and abs(math.sin(yaw - angle)) > 0.5:
                continue
            # Positive local Y points towards the wall, independently of line direction.
            if (a[1]-centre.y)*math.cos(yaw) - (a[0]-centre.x)*math.sin(yaw) < 0:
                yaw += math.pi
            segment = LineString([a, b])
            choices.append((footprint.distance(segment), centre.distance(segment), yaw))
    return min(choices)[2] if choices else angle


def _aligned(fit):
    @wraps(fit)
    def model(points, footprint, label="", facing_deg=None, back_wall=None) -> list[Solid] | None:
        points = np.asarray(points, float)
        if points.ndim != 2 or points.shape[1] < 3 or footprint.is_empty:
            return None
        points = points[np.isfinite(points[:, :3]).all(axis=1)]
        if len(points) < 10:
            return None
        yaw = 0.0 if facing_deg is None else math.radians(facing_deg + 90)
        if back_wall is not None:
            yaw = wall_angle(footprint, [LineString(back_wall)], yaw, square=True)
        frame = ItemFrame((0., 0.), yaw, 1., 0.)
        pts = frame.to_item(points)
        low, high = np.percentile(pts, [1, 99], axis=0)
        if min(high[:2] - low[:2]) < 0.1 or high[2] <= 0.025:
            return None
        parts = fit(pts, low, high, label.lower())
        if not parts or any(s.height < 0.001 for s in parts):
            return None
        if yaw:
            for s in parts:
                s.cx, s.cy = frame.xy_to_local([[s.cx, s.cy]])[0]
                s.yaw += yaw
                s.ring = frame.xy_to_local(s.ring).tolist()
                s.top_ring = frame.xy_to_local(s.top_ring).tolist()
                s.holes = [frame.xy_to_local(r).tolist() for r in s.holes]
        return parts
    return model


def _oval(cx, cy, w, d):
    return affinity.scale(Point(cx, cy).buffer(1, quad_segs=6), w/2, d/2)


def _rounded(x0, y0, x1, y1, r):
    r = min(r, (x1-x0)*0.45, (y1-y0)*0.45)
    return rectangle(x0+r, y0+r, x1-r, y1-r).buffer(r, quad_segs=4)


def _d_shape(cx, y0, back, w):
    rx, ry = w / 2, max(0.02, 0.55 * (back - y0))
    y_mid = y0 + ry
    pts = [(cx - rx, back)]
    for i in range(13):
        theta = math.pi + math.pi * i / 12
        pts.append((cx + rx * math.cos(theta), y_mid + ry * math.sin(theta)))
    pts.append((cx + rx, back))
    return Polygon(pts)


def _to_footprint_frame(solids, frame):
    if frame.angle or frame.origin != (0.0, 0.0):
        for s in solids:
            s.cx, s.cy = frame.xy_to_local([[s.cx, s.cy]])[0]
            s.yaw += frame.angle
            s.ring = frame.xy_to_local(s.ring).tolist()
            s.top_ring = frame.xy_to_local(s.top_ring).tolist()
            s.holes = [frame.xy_to_local(ring).tolist() for ring in s.holes]
    return solids


@_aligned
def fit_toilet(points, low, high, label):
    x0, y0, z0 = low
    x1, y1, z1 = high
    w, d, x = x1-x0, y1-y0, (x1+x0)/2
    if not (0.23 <= w <= 0.85 and 0.30 <= d <= 1.1 and 0.27 <= z1 <= 1.35):
        return None
    front = points[points[:, 1] < y0 + 0.65*d]
    seat = min(z1, float(np.percentile(front[:, 2], 99))) if len(front) >= 10 else min(z1, 0.44)
    seat = min(z1, max(0.30, min(0.58, seat)))
    upper = points[points[:, 2] > seat + 0.06]
    raised = z1 > seat + 0.07 and len(upper) >= 10
    span = np.percentile(upper[:, 1], [3, 97]) if raised else None
    tank = raised and span[1] - span[0] > 0.08
    back = max(y0 + 0.56*d, min(y1 - 0.035, span[0])) if tank else y1 - max(0.035, 0.07*d)
    length = back - y0
    y = y0 + length/2
    outline = _d_shape(x, y0, back, w)
    inner = affinity.scale(outline, 0.66, 0.68)
    centre = points[((points[:, 0]-x)/(0.26*w))**2 + ((points[:, 1]-y)/(0.26*length))**2 < 1]
    closed = not (raised and not tank) and np.sum(abs(centre[:, 2]-seat) < 0.035) >= 8
    # The measured lid includes its thickness. A suspended bowl's body height
    # is independent of the seat level above the finished floor.
    lid = 0.015
    if closed and z0 > 0.08 and label != "wc_floor":
        lid = min(0.035, max(lid, seat - 0.45))
    top = seat - (lid if closed else 0)
    rim = top - 0.022
    under = min(z0, seat - 0.30)
    standing = under < 0.08 or label == "wc_floor"
    bottom = 0.0 if standing else under
    base = max(bottom, rim - 0.14) if standing else bottom
    lower = affinity.scale(outline, 0.62, 0.62, origin=(x, back))
    parts = [taper("bowl", lower, outline, base, rim - 0.045, "measured" if z0 <= base + 0.02 else "prior"),
             extrusion("rim", Polygon(outline.exterior, [inner.exterior]), rim - 0.045, rim, "prior"),
             extrusion("seat", Polygon(outline.exterior, [inner.exterior]), rim, top, "prior")]
    if standing and base > 0:
        parts.append(extrusion("pedestal", lower, bottom, base, "measured" if z0 <= bottom + 0.03 else "prior"))
    if closed:
        parts.append(extrusion("closed_lid", outline, top, seat))
    elif raised and not tank:
        parts.append(box("open_lid", x0+0.03, x1-0.03, back-0.025, back, seat, z1))
    if tank:
        parts.append(extrusion("cistern", _rounded(x0, back, x1, y1, 0.025), seat, z1))
    parts.append(box("back_housing", x0, x1, back, y1, base, rim, "prior"))
    return parts


def _recess(outline, hole, bottom, floor, top):
    return [extrusion("base", outline, bottom, floor, "prior"),
            extrusion("rim", Polygon(outline.exterior, [hole.exterior]), floor, top)]


@_aligned
def fit_washbasin(points, low, high, label):
    x0, y0, z0 = low
    x1, y1, z1 = high
    w, d, x, y = x1-x0, y1-y0, (x1+x0)/2, (y1+y0)/2
    if not (0.22 <= w <= 2.5 and 0.16 <= d <= 1.1 and 0.48 <= z1 <= 1.55):
        return None
    # A tap or a mirror above the rear edge must not set the rim height.
    front = points[(points[:, 1] < y+0.18*d) & (points[:, 2] < 1.10)]
    if len(front) < 10:
        return None
    rim = min(float(np.percentile(front[:, 2], 98)), z1)
    if rim < 0.47:
        return None
    # A low-profile mixer stays inside the observed upper envelope.
    rim = min(rim, z1-0.03)
    support = points[points[:, 2] < rim-0.20]
    supported = len(support) >= max(10, len(points)*0.015)
    cabinet = label == "vanity" or (supported and np.ptp(np.percentile(support[:, 0], [3, 97])) > 0.58*w
                                    and z0 < rim-0.31)
    pedestal = label == "pedestal sink" or (supported and not cabinet and z0 < 0.15)
    edge = points[(abs(points[:, 0]-x) > 0.40*w) & (points[:, 2] > rim-0.22)]
    counter = label == "countertop basin" or (len(edge) >= 20 and np.percentile(edge[:, 2], 95) < rim-0.055)
    hand = w < 0.49 or label in ("hand basin", "handwaschbecken")
    body = _rounded(x0, y0, x1, y1, 0.025 if cabinet else 0.055)
    bw, bd = min(w*0.78, 0.72), d*0.64
    cy = y-0.055*d
    bowl = _oval(x, cy, bw, bd)
    if cabinet or label == "inset basin":
        bowl = _rounded(x-bw/2, cy-bd/2, x+bw/2, cy+bd/2, 0.055)
    middle = points[(abs(points[:, 0]-x) < bw*0.32) & (abs(points[:, 1]-cy) < bd*0.32)]
    inside = middle[(middle[:, 2] < rim-0.035) & (middle[:, 2] > rim-0.20)]
    depth = float(rim-np.percentile(inside[:, 2], 10)) if len(inside) >= 10 else (0.075 if hand else 0.11)
    floor = rim-depth
    underside = min(floor-0.02, max(z0, rim-0.19))
    cab_inset = min(0.015, 0.04*min(w, d))
    parts = []
    if counter:
        parts.append(extrusion("countertop", body, underside-0.03, underside, "prior"))
        body = affinity.scale(bowl, 1.10, 1.10)
    lower = (_rounded(x0+cab_inset, y0+cab_inset, x1-cab_inset, y1, 0.025)
             if cabinet and not counter else affinity.scale(body, 0.78, 0.78))
    parts += [taper("basin", lower, body, underside, floor, "prior"),
              extrusion("rim", Polygon(body.exterior, [bowl.exterior]), floor, rim)]
    if cabinet or pedestal or supported:
        bottom = 0. if z0 < 0.06 else z0
        end = underside - (0.03 if counter else 0)
        if bottom >= end:
            bottom = 0.
        source = "measured" if supported else "prior"
        if cabinet:
            parts.append(box("cabinet", x0+cab_inset, x1-cab_inset, y0+cab_inset, y1, bottom, end, source))
        elif pedestal:
            parts.append(cylinder("pedestal", x, y+0.12*d, min(0.10, w*0.19), bottom, end, "prior"))
        else:
            (ax, ay), (bx, by) = np.percentile(support[:, :2], [3, 97], axis=0)
            if min(bx-ax, by-ay) >= 0.04:
                parts.append(extrusion("shroud", _rounded(ax, ay, bx, by, 0.03), bottom, end))
            else:
                parts.append(cylinder("trap", (ax+bx)/2, (ay+by)/2, 0.025, bottom, end, "prior"))
    tap = min(z1-rim, 0.22)
    if tap > 0.025:
        ty = y1 - 0.1*d
        parts.extend([cylinder("tap", x, ty, 0.018, underside if counter else rim, rim+tap, "prior"),
                      box("spout", x-0.014, x+0.014, ty-min(0.14, d*0.3), ty, rim+tap-0.022, rim+tap, "prior")])
    return parts


@_aligned
def fit_bathtub(points, low, high, label):
    x0, y0, z0 = low
    x1, y1, z1 = high
    if min(x1-x0, y1-y0) < 0.38 or max(x1-x0, y1-y0) > 2.7 or not 0.22 < z1 < 1.05:
        return None
    outline = _rounded(x0, y0, x1, y1, 0.025)
    hole = _rounded(x0+0.075, y0+0.075, x1-0.075, y1-0.075, 0.18)
    centre = points[(points[:, 0] > x0+0.15) & (points[:, 0] < x1-0.15)
                    & (points[:, 1] > y0+0.15) & (points[:, 1] < y1-0.15)]
    floor = np.percentile(centre[:, 2], 8) if len(centre) >= 10 else 0.10
    # A visible apron reaching the floor distinguishes a built-in bath from a raised shell.
    bottom = 0. if z0 < 0.02 else z0
    if z1-bottom < 0.15:
        bottom = 0.
    return _recess(outline, hole, bottom, float(np.clip(floor, bottom+0.025, z1-0.10)), z1)


@_aligned
def fit_shower(points, low, high, label):
    x0, y0, z0 = low
    x1, y1, z1 = high
    if min(x1-x0, y1-y0) < 0.30 or max(x1-x0, y1-y0) > 2.8 or z1 > 2.8:
        return None
    outline = _rounded(x0, y0, x1, y1, 0.025)
    tray = z1 if z1 <= 0.30 else 0.06
    parts = _recess(outline, outline.buffer(-0.035), 0., tray*0.45, tray)
    if z1 > tray:
        parts[-1].source = "prior"
        for name, axis, side, bounds in (
            ("screen", 1, y0, (x0, x1, y0, y0+0.01)),
            ("back", 1, y1, (x0, x1, y1-0.01, y1)),
            ("left", 0, x0, (x0, x0+0.01, y0+0.01, y1-0.01)),
            ("right", 0, x1, (x1-0.01, x1, y0+0.01, y1-0.01)),
        ):
            panel = points[(points[:, 2] > tray) & (abs(points[:, axis]-side) < 0.045)]
            if len(panel) >= 10 and np.ptp(panel[:, 2]) > 0.3:
                parts.append(box(name, *bounds, tray, min(z1, float(panel[:, 2].max()))))
    return parts


def fit_kitchen_sink(footprint: Polygon, top: float, *, wall_side: int = 1) -> list[Solid]:
    """Recessed kitchen sink with thin worktop-level rim, 1-2 rounded bowls and a small prior tap."""
    from samcloud.bim.furniture_recon.geometry import frame_for_footprint

    frame = frame_for_footprint(footprint, 1.0, 0.0)
    fp = frame.polygon_to_item(footprint)
    x0, y0, x1, y1 = fp.bounds
    w, d = x1 - x0, y1 - y0
    rim_h, depth, wall_t = 0.012, 0.17, 0.012
    bottom = top - depth
    if w < 0.25 or d < 0.25:
        return [extrusion("sink", footprint, bottom, top, "prior")]
    side_pad = min(0.045, 0.10 * w)
    front_pad = min(0.05, 0.14 * d)
    back_pad = min(0.085, 0.22 * d)
    if wall_side >= 0:
        by0, by1, tap_y, spout_dir = y0 + front_pad, y1 - back_pad, y1 - 0.5 * back_pad, -1.0
    else:
        by0, by1, tap_y, spout_dir = y0 + back_pad, y1 - front_pad, y0 + 0.5 * back_pad, 1.0
    bd = max(by1 - by0, 0.20)
    r = min(0.035, 0.18 * bd)
    if w >= 0.90 and w - 2 * side_pad >= 0.60:
        bw1, bw2, bx0, gap = min(0.40, 0.42 * w), min(0.24, 0.26 * w), x0 + side_pad, 0.03
        bowls_bounds = [(bx0, bx0 + bw1), (bx0 + bw1 + gap, bx0 + bw1 + gap + bw2)]
    else:
        bw = min(0.48, w - 2 * side_pad)
        bx0 = x0 + side_pad if w >= 0.72 else 0.5 * (x0 + x1) - 0.5 * bw
        bowls_bounds = [(bx0, bx0 + bw)]
    bowls = [_rounded(a, by0, b, by1, r) for a, b in bowls_bounds]
    if not all(fp.buffer(-wall_t).contains(bowl) for bowl in bowls):
        return [extrusion("sink", footprint, bottom, top, "prior")]
    parts: list[Solid] = [extrusion("rim", Polygon(fp.exterior, [b.exterior for b in bowls]), top - rim_h, top, "prior")]
    for bowl, (a, b) in zip(bowls, bowls_bounds):
        outer = _rounded(a - wall_t, by0 - wall_t, b + wall_t, by1 + wall_t, r + 0.004)
        parts.append(extrusion("bowl", Polygon(outer.exterior, [bowl.exterior]), bottom + wall_t, top - rim_h, "prior"))
        parts.append(extrusion("basin", outer, bottom, bottom + wall_t, "prior"))
    tx = 0.5 * sum(bowls_bounds[0])
    tap_h, spout_len = 0.16, min(0.11, 0.45 * bd)
    sy0, sy1 = sorted((tap_y, tap_y + spout_dir * spout_len))
    parts.extend([
        cylinder("tap", tx, tap_y, 0.014, top, top + tap_h, "prior"),
        box("spout", tx - 0.011, tx + 0.011, sy0, sy1, top + tap_h - 0.018, top + tap_h, "prior"),
    ])
    return _to_footprint_frame(parts, frame)


def fit_cooktop(footprint: Polygon, top: float) -> list[Solid]:
    """Thin cooktop plate with four flat circular cooking zones."""
    from samcloud.bim.furniture_recon.geometry import frame_for_footprint

    frame = frame_for_footprint(footprint, 1.0, 0.0)
    fp = frame.polygon_to_item(footprint)
    x0, y0, x1, y1 = fp.bounds
    w, d = x1 - x0, y1 - y0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    plate_h, zone_h = 0.015, 0.006
    parts: list[Solid] = [extrusion("hob", fp, top, top + plate_h, "prior")]
    if w >= 0.25 and d >= 0.25:
        r_big = min(0.10, 0.19 * min(w, d))
        r_small = 0.80 * r_big
        for dx, dy, r in (
            (-0.24 * w, -0.22 * d, r_big), (0.24 * w, -0.22 * d, r_small),
            (-0.24 * w, 0.22 * d, r_small), (0.24 * w, 0.22 * d, r_big),
        ):
            parts.append(cylinder("zone", cx + dx, cy + dy, r, top + plate_h, top + plate_h + zone_h, "prior"))
    return _to_footprint_frame(parts, frame)
