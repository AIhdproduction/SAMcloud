# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The stair layer of a plan whose stairs were edited: every flight drawn from the plan dict, straight ones like the pipeline."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

STAIR_LAYER = "A-STAI"
STAIR_COLOUR = 3
HOLE_LAYER = "A-STAI-OBEN"  # dashed: above the section; not A-OBEN, whose closed outlines are read back as wall cabinets
CUT_M, CUT_SLANT = 1.0, math.radians(20.0)


def edited(plan: Any) -> bool:
    return bool((getattr(plan, "source", None) or {}).get("stairs_edited"))


def stair_entities(plan: Any) -> list[dict[str, Any]]:
    from samcloud.ortho.vector.indoor import flight_entities

    upm = float(plan.units_per_metre or 1.0)
    output: list[dict[str, Any]] = []
    for stair in plan.stairs or []:
        if (stair.get("evidence") or {}).get("shaft"):
            drawn = _measured(stair, upm, float(getattr(plan, "floor_z", 0.0) or 0.0))
        elif stair.get("treads"):
            drawn = _curved(stair, upm)
        else:
            drawn = flight_entities([SimpleNamespace(start=[float(v) / upm for v in stair["start"][:2]], direction_deg=float(stair["direction_deg"]),
                                                     riser_count=int(stair["riser_count"]), tread_depth_m=float(stair["tread_depth_m"]),
                                                     width_m=float(stair["width_m"]))], upm)
        if isinstance(stair.get("landing"), dict):
            drawn.append({"type": "polyline", "points": [list(map(float, p[:2])) for p in stair["landing"]["outline"]], "closed": True, "holes": [], "layer_role": "detail"})
        drawn += [{"type": "polyline", "points": [list(map(float, p[:2])) for p in railing["axis"]], "closed": False, "layer_role": "detail", "_railing": True}
                  for railing in stair.get("railings") or [] if railing.get("axis")]
        output += [{**entity, "_stair_id": str(stair.get("id"))} for entity in drawn]
    return output


def hole_entities(plan: Any) -> list[dict[str, Any]]:
    """The edge of the opening in the ceiling over every measured stair that arrives at the floor above."""
    from samcloud.scan_cad.stair_parts import stair_shaft

    upm, stairs = float(plan.units_per_metre or 1.0), plan.stairs or []
    shape = {id(stair): [Polygon([(p[0] / upm, p[1] / upm) for p in stair["footprint"]]).buffer(0)] for stair in stairs}
    for stair in stairs:
        if isinstance(stair.get("landing"), dict):
            shape[id(stair)].append(Polygon([(p[0] / upm, p[1] / upm) for p in stair["landing"]["outline"]]).buffer(0))
    output = []
    for stair in stairs:
        if not (stair.get("evidence") or {}).get("arrives"):
            continue
        parts = list(shape[id(stair)])
        for below in stairs:  # the flight and its landing from which this one goes on
            if below is not stair and abs(below["to_z"] - stair["from_z"]) <= 0.2 * upm and min(a.distance(b) for a in shape[id(below)] for b in parts) <= 0.3:
                parts += shape[id(below)]
        ring = stair_shaft(parts).exterior.coords[:-1]
        output.append({"type": "polyline", "points": [[x * upm, y * upm] for x, y in ring], "closed": True, "holes": [], "layer_role": "detail", "_stair_hole": str(stair.get("id"))})
    return output


def _measured(stair: dict[str, Any], upm: float, floor_z: float) -> list[dict[str, Any]]:
    """A flight of a scan: edge of every tread, walking line with an arrow going up, cut line and step count."""
    if stair.get("treads"):
        rings = [np.asarray(ring, dtype=float)[:, :2] / upm for ring in stair["treads"]]
    else:
        turn, depth = math.radians(float(stair["direction_deg"])), float(stair["tread_depth_m"])
        along = np.asarray((math.cos(turn), math.sin(turn)))
        half, foot = np.asarray((-along[1], along[0])) * float(stair["width_m"]) / 2, np.asarray(stair["start"][:2], dtype=float) / upm
        rings = [np.asarray([foot + along * depth * k - half, foot + along * depth * (k + 1) - half, foot + along * depth * (k + 1) + half, foot + along * depth * k + half])
                 for k in range(int(stair["riser_count"]) - 1)]
    if not rings:
        return []
    drawn: list[dict[str, Any]] = [{"type": "polyline", "points": (ring * upm).tolist(), "closed": True, "holes": [], "layer_role": "detail"} for ring in rings]
    centres = [np.asarray(Polygon(ring).centroid.coords[0]) for ring in rings]
    line = _walking_line(np.asarray(stair["start"][:2], dtype=float) / upm, rings)
    tip, heading = line[-1], _heading(line, len(line) - 1)
    across = np.asarray((-heading[1], heading[0]))
    drawn.append({"type": "polyline", "closed": False, "layer_role": "detail", "points": [
        (point * upm).tolist() for point in (*line, tip - heading * 0.18 + across * 0.12, tip, tip - heading * 0.18 - across * 0.12)]})

    riser = float(stair["riser_height_m"])
    cut = math.ceil((CUT_M - (float(stair["from_z"]) - floor_z) / upm) / riser) - 1  # the tread the horizontal section passes through
    if 0 <= cut < len(rings) - 1:
        slanted = _heading(np.asarray([np.asarray(stair["start"][:2], dtype=float) / upm, *centres]), cut + 1)
        slanted = np.asarray((-slanted[1], slanted[0])) * math.cos(CUT_SLANT) + slanted * math.sin(CUT_SLANT)
        near = unary_union([Polygon(ring).buffer(0.005) for ring in rings[max(cut - 2, 0):cut + 3]])
        for shift in (-0.03, 0.03):
            middle = centres[cut] + np.asarray((-slanted[1], slanted[0])) * shift
            seen = LineString([middle - slanted * 5.0, middle + slanted * 5.0]).intersection(near)
            parts = [part for part in getattr(seen, "geoms", [seen]) if part.geom_type == "LineString" and part.length > 0.1]
            if parts:
                best = min(parts, key=lambda part: part.distance(Point(middle)))
                drawn.append({"type": "polyline", "closed": False, "layer_role": "detail", "_cut": True, "points": [[x * upm, y * upm] for x, y in best.coords]})

    text = f"Stairs {int(stair['riser_count'])} risers {riser * 100:.1f}/{float(stair['tread_depth_m']) * 100:.1f} cm"
    footprint = unary_union([Polygon(ring).buffer(0.005) for ring in rings])
    box = np.asarray(footprint.minimum_rotated_rectangle.exterior.coords)
    sides = box[1:3] - box[:2]
    long = sides[int(np.argmax(np.hypot(*sides.T)))]
    length, long = float(np.hypot(*long)), long / max(float(np.hypot(*long)), 1e-9)
    height = min(0.08, 0.9 * length / (0.62 * len(text)))
    angle = (math.degrees(math.atan2(long[1], long[0])) + 90.0) % 180.0 - 90.0  # never upside down
    place = np.asarray(footprint.centroid.coords[0]) + np.asarray((-long[1], long[0])) * 1.2 * height  # beside the walking line
    drawn.append({"type": "text", "text": text, "point": (place * upm).tolist(), "height": height, "rotation": angle, "layer_role": "label"})
    return drawn


def _walking_line(start: np.ndarray, rings: list[np.ndarray]) -> np.ndarray:
    """From the first nosing over the middle of every nosing to the last tread, bent smoothly where the stair turns."""
    from scipy.interpolate import CubicSpline

    points, edges, shapes = [start], [np.zeros(2)], [Polygon(ring).buffer(0) for ring in rings]
    for low, high in zip(shapes, shapes[1:]):
        shared = low.buffer(0.01).intersection(high.exterior)
        ends = np.asarray([point for part in getattr(shared, "geoms", [shared]) for point in part.coords]) if not shared.is_empty else np.zeros((0, 2))
        if len(ends) >= 2:  # the two farthest points: the ends of the nosing between them
            away = np.hypot(*(ends[:, None] - ends[None]).transpose(2, 0, 1))
            first, last = ends[list(np.unravel_index(away.argmax(), away.shape))]
            points.append((first + last) / 2)
            edges.append((last - first) / max(float(away.max()), 1e-9))
    tip, across = np.asarray(shapes[-1].centroid.coords[0]) - points[-1], edges[-1]
    points.append(points[-1] + tip - across * float(tip @ across))  # square to the last nosing, whatever the shape of the last tread
    middles = np.asarray(points)
    for index in range(1, len(points) - 1):  # half way to the straight line between its neighbours, along its nosing: no waves
        way, normal = middles[index + 1] - middles[index - 1], np.asarray((-edges[index][1], edges[index][0]))
        if abs(float(way @ normal)) > 1e-6:
            share = float((middles[index] - middles[index - 1]) @ normal) / float(way @ normal)
            points[index] = (middles[index] + middles[index - 1] + np.clip(share, 0.0, 1.0) * way) / 2
    line = np.asarray([point for index, point in enumerate(points) if index == 0 or np.hypot(*(point - points[index - 1])) > 0.01])
    steps = np.diff(line, axis=0)
    turn = np.abs((np.diff(np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))))) if len(steps) > 1 else np.zeros(0)
    if not (turn > math.radians(5.0)).any():
        return line
    at = np.r_[0.0, np.cumsum(np.sqrt(np.hypot(*steps.T)))]
    return CubicSpline(at, line)(np.unique(np.concatenate([np.linspace(a, b, 6) for a, b in zip(at, at[1:])])))


def _heading(line: np.ndarray, at: int) -> np.ndarray:
    way = line[min(at + 1, len(line) - 1)] - line[max(at - 1, 0)]
    return way / max(float(np.linalg.norm(way)), 1e-9)


def _curved(stair: dict[str, Any], upm: float) -> list[dict[str, Any]]:
    """Every tread outline, the walking line with an arrow going up and the text."""
    rings = [np.asarray(ring, dtype=float)[:, :2] for ring in stair["treads"]]
    drawn: list[dict[str, Any]] = [{"type": "polyline", "points": ring.tolist(), "closed": True, "holes": [], "layer_role": "detail"} for ring in rings]
    line = np.asarray([stair["start"][:2], *[ring.mean(axis=0) for ring in rings]], dtype=float)
    heading = line[-1] - line[-2]
    heading = heading / max(float(np.linalg.norm(heading)), 1e-9)
    across = np.asarray((-heading[1], heading[0]))
    tip = line[-1]
    drawn.append({"type": "polyline", "closed": False, "layer_role": "detail", "points": [
        *line.tolist(), (tip - heading * 0.18 * upm + across * 0.12 * upm).tolist(), tip.tolist(), (tip - heading * 0.18 * upm - across * 0.12 * upm).tolist()]})
    middle = line[len(line) // 2]
    drawn.append({"type": "text", "text": "Stairs", "point": middle.tolist(), "height": 0.12, "rotation": math.degrees(math.atan2(heading[1], heading[0])),
                  "layer_role": "label"})
    return drawn


def redraw(result: Any, plan: Any) -> Any:
    """``result`` with the stairs of ``plan`` when an edit changed them, else ``result`` itself."""
    if not edited(plan):
        return result
    from dataclasses import replace

    from samcloud.dxf.result import LayerStatus

    entities = stair_entities(plan)
    layers = {**result.layers, STAIR_LAYER: entities}
    if HOLE_LAYER in layers:
        layers[HOLE_LAYER] = hole_entities(plan)
    return replace(result, layers=layers, layer_colors={STAIR_LAYER: STAIR_COLOUR, **result.layer_colors},
                   layer_linetypes={STAIR_LAYER: "CONTINUOUS", **result.layer_linetypes}, layer_hatches={STAIR_LAYER: False, **result.layer_hatches},
                   statuses={**result.statuses, STAIR_LAYER: LayerStatus(STAIR_LAYER, "ok" if entities else "empty", None, len(entities))})


__all__ = ["edited", "hole_entities", "redraw", "stair_entities"]
