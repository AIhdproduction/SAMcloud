# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Straight facades and sharp corners for building outlines (``buildings.outline_clean``).

A drone outline (DSM raster, facade traces, facade inset) often ends up with

* kinks: two neighbouring edges that are almost collinear (a few degrees, a few centimetres apart) - the facade
  is not one plane;
* chamfers and short-segment chains at the corners - in a section the corner looks rounded or bevelled;
* corners of 85-95 degrees on a rectangular building.

:func:`clean_outline` removes them generically:

1. collinear vertices (subdivisions) are dropped;
2. nearly collinear neighbours (turn < ``kink_angle_deg``, offset < ``kink_offset_m``) are merged into one line
   (least-squares line through both edges, weighted by length);
3. every corner chain (short segments between two long edges) is decided on its own: a *sharp* corner (intersection
   of the two main lines) or a *real arc* (round corner / curved facade) when the evidence says so - a circle fits
   the chain vertices and the measured facade points (``evidence_xy``) clearly better than the two lines, with a
   minimum radius and arc length.  Arcs are rebuilt as uniform circle facets and reported (``arcs``) so the DXF can
   draw a true ARC / bulge and the checks do not flag them; close calls are reported as ``candidates`` for the AI
   review (operation ``set_corner``);
4. corners within ``ortho_tol_deg`` of 90 degrees are made exactly rectangular (edge directions snapped to the
   building's dominant direction pair, vertices at the line intersections).

A step is kept only while the outline stays a valid simple polygon and its mean boundary displacement (symmetric
difference area / perimeter) and the largest vertex shift stay within ``max_mean_shift_m`` / ``max_shift_m``; with
measured facade points the mean point distance to the outline must not grow by more than ``max_fit_increase_m``.
The guard is graded: all steps, then without orthogonalisation, then only the corner chains, then nothing.  This
replaces the IoU guard against the irregular source polygon, which kept exactly the kinks and bevels it should remove.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from shapely.geometry import LineString, Polygon

DEFAULT_OUTLINE_CLEAN: dict[str, object] = {
    "enabled": True,
    "on_source": True,           # clean the source outline before the roof is built on it
    "on_facade": True,           # also clean the measured facade polygon of buildings.facade_inset
    "square_roof_outline": True,  # A rectangular facade may square the roof outline (else the facade rectangle stays inside the measured outline)
    "collinear_deg": 0.5,        # vertices turning less than this (and within collinear_m of the chord) are dropped
    "collinear_m": 0.02,
    "kink_angle_deg": 12.0,      # neighbouring edges turning less than this ...
    "kink_offset_m": 0.3,        # ... whose shared vertex lies this close to the line through their outer ends are one facade
    "short_m": 1.0,              # edges shorter than this between two long edges form a corner chain
    "chamfer_m": 1.5,            # a single bevel edge up to this long that splits a corner ...
    "chamfer_min_turn_deg": 15.0,  # ... (both its turns between this and 90 - this degrees) is a chamfer
    "min_corner_turn_deg": 25.0, # a chain must turn at least this much in total to be a corner
    "max_corner_shift_m": 1.5,   # the sharp corner may lie at most this far from the chain
    "ortho_tol_deg": 7.0,        # corners within this of 90 degrees become exactly rectangular
    "ortho_min_edge_m": 1.0,     # only edges at least this long are snapped
    "arc_min_segments": 3,       # a round corner has at least this many facets ...
    "arc_min_radius_m": 0.5,     # ... a radius of at least this ...
    "arc_min_length_m": 1.0,     # ... and an arc length of at least this
    "arc_max_rms_m": 0.05,       # circle residual of the chain vertices / facade points
    "arc_gain": 0.6,             # the circle must fit at least this much better (rms ratio) than the sharp corner
    "arc_uncertain": 0.85,       # rms ratio between arc_gain and this: uncertain -> AI candidate (kept sharp)
    "arc_facet_deg": 10.0,       # angular step of the rebuilt arc facets
    "arc_run_max_turn_deg": 35.0,  # a curved run: consecutive turns of one sign, each at most this ...
    "arc_run_uniformity": 0.2,   # ... and (without facade points) facet turns / lengths uniform within this share
    "arc_run_min_facets": 6,     # facets a curved run needs without facade points (with points: arc_min_segments)
    "evidence_band_m": 0.6,      # facade points this close to a chain count as its evidence
    "max_mean_shift_m": 0.25,    # mean boundary displacement limit of the cleaned outline
    "max_shift_m": 1.5,          # largest vertex move limit
    "max_fit_increase_m": 0.05,  # mean facade-point distance may grow at most this much
    "rectangle_iou": 0.97,       # An outline this close to its rectangle (area IoU) ...
    "rectangle_hausdorff_m": 0.3,  # ... and within this distance of it becomes that rectangle (sharp 90 degree corners)
}


def outline_clean_settings(value: Mapping[str, object] | None) -> dict[str, object]:
    """``buildings.outline_clean`` completed with the defaults."""
    result = dict(DEFAULT_OUTLINE_CLEAN)
    for key, item in (value or {}).items():
        if key not in result:
            continue
        if key in ("enabled", "on_facade", "on_source", "square_roof_outline"):
            result[key] = bool(item)
        elif key in ("arc_min_segments", "arc_run_min_facets"):
            result[key] = int(item)
        else:
            result[key] = float(item)
    return result


# ------------------------------------------------------------------------------------------------ ring helpers

def ring_xy(polygon: Polygon) -> np.ndarray:
    """CCW exterior ring of a polygon as (N, 2) without the repeated last point."""
    coords = np.asarray(polygon.exterior.coords, dtype=float)[:-1, :2]
    if len(coords) >= 3 and _signed_area(coords) < 0:
        coords = coords[::-1]
    return coords


def _signed_area(xy: np.ndarray) -> float:
    return 0.5 * float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))


def turn_angles(xy: np.ndarray) -> np.ndarray:
    """Signed turn (degrees, left positive) at every vertex of a closed ring."""
    xy = np.asarray(xy, dtype=float)
    incoming = xy - np.roll(xy, 1, axis=0)
    outgoing = np.roll(xy, -1, axis=0) - xy
    cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    dot = np.einsum("ij,ij->i", incoming, outgoing)
    return np.degrees(np.arctan2(cross, dot))


def edge_lengths(xy: np.ndarray) -> np.ndarray:
    """Length of edge i (vertex i -> i+1)."""
    xy = np.asarray(xy, dtype=float)
    return np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)


def _point_line_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    direction = b - a
    length = float(np.linalg.norm(direction))
    if length < 1e-12:
        return float(np.linalg.norm(point - a))
    return abs(float(direction[0] * (point - a)[1] - direction[1] * (point - a)[0])) / length


def drop_collinear(xy: np.ndarray, angle_deg: float = 0.5, offset_m: float = 0.02) -> np.ndarray:
    """Remove vertices that turn less than ``angle_deg`` or lie within ``offset_m`` of their neighbours' chord, and
    duplicate vertices."""
    points = [np.asarray(p, dtype=float) for p in np.asarray(xy, dtype=float)]
    changed = True
    while changed and len(points) > 3:
        changed = False
        for index in range(len(points)):
            previous, current, following = points[index - 1], points[index], points[(index + 1) % len(points)]
            if np.linalg.norm(current - previous) < 1e-3:  # duplicates and millimetre slivers
                points.pop(index)
                changed = True
                break
            a = current - previous
            b = following - current
            if np.linalg.norm(b) < 1e-3:
                continue
            turn = abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))))
            needle = turn > 165.0 and min(float(np.linalg.norm(a)), float(np.linalg.norm(b))) < 1.5  # Spike / sliver tip
            if turn < angle_deg or needle or (turn < 45.0 and _point_line_distance(current, previous, following) < offset_m):
                points.pop(index)
                changed = True
                break
    return np.asarray(points, dtype=float)


# ------------------------------------------------------------------------------------------------ arcs

def fit_circle(points: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """Algebraic circle fit (Kasa): (centre, radius, rms residual) or None."""
    points = np.asarray(points, dtype=float)[:, :2]
    if len(points) < 3:
        return None
    x, y = points[:, 0], points[:, 1]
    matrix = np.column_stack((x, y, np.ones(len(points))))
    rhs = x * x + y * y
    try:
        solution, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None
    centre = solution[:2] / 2.0
    radius_sq = float(solution[2] + centre @ centre)
    if not np.isfinite(radius_sq) or radius_sq <= 1e-9:
        return None
    radius = math.sqrt(radius_sq)
    residual = np.linalg.norm(points - centre, axis=1) - radius
    return centre, radius, float(np.sqrt(np.mean(residual ** 2)))


def _line_through(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    direction = b - a
    return a, direction / max(float(np.linalg.norm(direction)), 1e-12)


def _intersect(first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    (p, r), (q, s) = first, second
    cross = float(r[0] * s[1] - r[1] * s[0])
    if abs(cross) < 1e-9:
        return None
    t = float((q - p)[0] * s[1] - (q - p)[1] * s[0]) / cross
    return p + t * r


def _corner_rms(points: np.ndarray, first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray],
                corner: np.ndarray) -> float:
    """RMS distance of points to the sharp corner (the two half lines meeting at ``corner``)."""
    if not len(points):
        return 0.0
    distances = []
    for point in points:
        best = []
        for origin, direction in (first, second):
            relative = point - corner
            along = float(relative @ direction)
            foot = corner + direction * along
            best.append(float(np.linalg.norm(point - foot)))
        distances.append(min(best))
    return float(np.sqrt(np.mean(np.square(distances))))


def _arc_points(centre: np.ndarray, radius: float, start: np.ndarray, end: np.ndarray, turn_sign: float,
                facet_deg: float) -> np.ndarray:
    """Uniform facets of the circle arc from ``start`` to ``end`` (projected onto the circle), CCW when turn_sign>0."""
    a0 = math.atan2(start[1] - centre[1], start[0] - centre[0])
    a1 = math.atan2(end[1] - centre[1], end[0] - centre[0])
    sweep = a1 - a0
    if turn_sign > 0:
        while sweep <= 0:
            sweep += 2 * math.pi
    else:
        while sweep >= 0:
            sweep -= 2 * math.pi
    steps = max(2, int(math.ceil(abs(math.degrees(sweep)) / max(facet_deg, 1.0))))
    angles = a0 + sweep * np.linspace(0.0, 1.0, steps + 1)
    return np.column_stack((centre[0] + radius * np.cos(angles), centre[1] + radius * np.sin(angles)))


# ------------------------------------------------------------------------------------------------ detection

def find_kinks(xy: np.ndarray, *, angle_deg: float = 12.0, offset_m: float = 0.3, min_turn_deg: float = 0.5,
               min_edge_m: float = 0.0) -> list[int]:
    """Vertices where two neighbouring edges are nearly collinear (a facade kink)."""
    xy = np.asarray(xy, dtype=float)
    count = len(xy)
    if count < 4:
        return []
    turns = turn_angles(xy)
    lengths = edge_lengths(xy)
    out = []
    for index in range(count):
        turn = abs(float(turns[index]))
        if not (min_turn_deg <= turn < angle_deg):
            continue
        if min(lengths[index - 1], lengths[index]) < min_edge_m:
            continue
        if _point_line_distance(xy[index], xy[index - 1], xy[(index + 1) % count]) < offset_m:
            out.append(index)
    return out


def find_corner_chains(xy: np.ndarray, settings: Mapping[str, object] | None = None) -> list[dict]:
    """Corner chains of a closed ring: runs of short edges (or one bevel edge) between two long edges.

    Each chain is ``{"edges": [edge indices of the short run], "before": edge index, "after": edge index,
    "turn_deg": total turn, "kind": "chain" | "chamfer"}`` (edge i = vertex i -> i+1)."""
    cfg = outline_clean_settings(settings)
    xy = np.asarray(xy, dtype=float)
    count = len(xy)
    if count < 4:
        return []
    lengths = edge_lengths(xy)
    turns = turn_angles(xy)
    short = float(cfg["short_m"])
    chamfer = float(cfg["chamfer_m"])
    lo = float(cfg["chamfer_min_turn_deg"])
    min_turn = float(cfg["min_corner_turn_deg"])
    is_short = lengths < short
    if is_short.all():
        return []
    chains: list[dict] = []
    seen: set[int] = set()
    start = int(np.flatnonzero(~is_short)[0])
    index = (start + 1) % count
    visited = 0
    while visited < count:
        if is_short[index] and index not in seen:
            run = []
            cursor = index
            while is_short[cursor] and len(run) < count:
                run.append(cursor)
                seen.add(cursor)
                cursor = (cursor + 1) % count
            before, after = (run[0] - 1) % count, cursor
            vertices = [(edge) % count for edge in run] + [cursor]  # vertices at the run's ends and inside
            total = float(sum(turns[v] for v in vertices))
            rectilinear = all(abs(abs(float(turns[v])) - 90.0) <= 10.0 or abs(float(turns[v])) <= 2.0 for v in vertices)
            if abs(total) >= min_turn and not rectilinear:  # a right-angled jog / narrow wing end is sharp, not a bevel
                chains.append({"edges": run, "before": before, "after": after, "turn_deg": round(total, 2), "kind": "chain"})
            visited += len(run)
            index = cursor
            continue
        visited += 1
        index = (index + 1) % count
    chained = {edge for chain in chains for edge in chain["edges"]}
    for edge in range(count):  # single bevel edges that split a corner
        if edge in chained or is_short[edge] or lengths[edge] > chamfer:
            continue
        first, second = float(turns[edge]), float(turns[(edge + 1) % count])
        if first * second <= 0:
            continue
        if not (lo <= abs(first) <= 90.0 - lo and lo <= abs(second) <= 90.0 - lo):
            continue
        before, after = (edge - 1) % count, (edge + 1) % count
        if lengths[before] <= lengths[edge] or lengths[after] <= lengths[edge]:
            continue
        chains.append({"edges": [edge], "before": before, "after": after, "turn_deg": round(first + second, 2), "kind": "chamfer"})
    return chains


def chain_points(xy: np.ndarray, chain: dict) -> np.ndarray:
    """Vertices of a chain: from the end of the edge before to the start of the edge after."""
    count = len(xy)
    indices = [chain["edges"][0]] + [(edge + 1) % count for edge in chain["edges"]]
    return np.asarray([xy[i] for i in indices], dtype=float)


def decide_corner(xy: np.ndarray, chain: dict, settings: Mapping[str, object] | None = None,
                  evidence_xy: np.ndarray | None = None, photo_fn=None, advisor=None) -> dict:
    """Sharp corner or arc for one chain: ``{"decision": "sharp" | "arc" | "keep", "corner", "arc", "rms_arc",
    "rms_sharp", "uncertain", "photo"}``.

    Evidence (brief 4b): the facade points (circle vs. corner fit) and, when ``photo_fn(corner, circle)`` is given, the SAM
    labels of >= 2 photo views (:mod:`samcloud.buildings.corner_photos`).  An arc needs points *or* photos supporting it
    and no photo contradiction; photos contradicting the points give a sharp corner marked uncertain (AI candidate).
    Without photos the points decide (``photo: "none"``).  An uncertain corner with a geometric arc is put to the run's AI
    advisor (``advisor`` or :func:`samcloud.assistant.advisor.current`; ``info["ai"]``); no answer = the rule above."""
    cfg = outline_clean_settings(settings)
    count = len(xy)
    before_line = _line_through(xy[chain["before"]], xy[(chain["before"] + 1) % count])
    after_line = _line_through(xy[chain["after"]], xy[(chain["after"] + 1) % count])
    points = chain_points(xy, chain)
    corner = _intersect(before_line, after_line)
    info: dict = {"decision": "keep", "corner": None, "arc": None, "rms_arc": None, "rms_sharp": None, "uncertain": False,
                  "turn_deg": chain["turn_deg"], "kind": chain["kind"]}
    if corner is None:
        return info
    shift = float(np.min(np.linalg.norm(points - corner, axis=1)))
    info["corner"] = corner.tolist()
    sample = points
    near = _near_evidence(np.vstack([points, corner[None, :]]), evidence_xy, float(cfg["evidence_band_m"]))
    evidenced = len(near) >= 8
    if evidenced:
        sample = np.vstack([points, near])
    circle = fit_circle(sample) if len(points) >= 3 else None
    rms_sharp = _corner_rms(sample, (corner, -before_line[1]), (corner, after_line[1]), corner)
    info["rms_sharp"] = round(rms_sharp, 4)
    arc_ok = False
    if circle is not None and len(chain["edges"]) >= int(cfg["arc_min_segments"]):
        centre, radius, rms = circle
        info["rms_arc"] = round(rms, 4)
        sweep = math.radians(abs(chain["turn_deg"]))
        length = radius * sweep
        turns = turn_angles(xy)
        inner = [turns[(edge + 1) % count] for edge in chain["edges"][:-1]]
        same_sign = all(t * chain["turn_deg"] > 0 for t in inner) if inner else True
        ratio = rms / max(rms_sharp, 1e-6)
        if (same_sign and radius >= float(cfg["arc_min_radius_m"]) and length >= float(cfg["arc_min_length_m"])
                and rms <= float(cfg["arc_max_rms_m"])):
            if ratio <= float(cfg["arc_gain"]) and evidenced:  # an arc needs measured facade points
                arc_ok = True
                info["arc"] = {"centre": centre.tolist(), "radius": round(radius, 4), "sweep_deg": round(math.degrees(sweep), 2)}
            elif ratio <= float(cfg["arc_uncertain"]) or (ratio <= float(cfg["arc_gain"]) and not evidenced):
                info["uncertain"] = True  # the vertices look round but nothing measured proves it: AI candidate
    info["photo"] = "none"
    if photo_fn is not None and circle is not None:
        from samcloud.buildings.corner_photos import photo_verdict

        centre, radius, _rms = circle
        try:
            votes = photo_fn(corner, {"centre": np.asarray(centre).tolist(), "radius": float(radius)})
        except Exception:  # noqa: BLE001 - photos are optional evidence
            votes = None
        verdict = photo_verdict(votes)
        info["photo"] = {"verdict": verdict, **(votes or {})}
        geometric = info.get("rms_arc") is not None and float(radius) >= float(cfg["arc_min_radius_m"])
        if verdict == "sharp" and arc_ok:
            arc_ok = False
            info["arc"] = None
            info["uncertain"] = True  # points say round, photos say sharp: sharp, the AI may check
        elif verdict == "arc" and not arc_ok and geometric and info["uncertain"]:
            arc_ok = True  # the photos prove the round corner the points only suggested
            info["uncertain"] = False
            info["arc"] = {"centre": np.asarray(centre).tolist(), "radius": round(float(radius), 4),
                           "sweep_deg": round(abs(float(chain["turn_deg"])), 2), "evidence": "photo"}
    if info["uncertain"] and circle is not None and float(circle[1]) >= float(cfg["arc_min_radius_m"]):
        from samcloud.assistant.advisor import resolve

        ai = resolve(advisor)
        if ai is not None:
            centre, radius, rms = circle
            choice = ai.ask("corner_shape", "Is this building corner round (arc) or sharp in reality?", ["sharp", "arc"],
                            photos=ai.site_photos(corner), default="sharp",
                            context={"radius_m": round(float(radius), 2), "turn_deg": chain["turn_deg"], "rms_arc_m": round(float(rms), 3),
                                     "rms_sharp_m": info["rms_sharp"], "facade_points_near": bool(evidenced), "photo_votes": info["photo"]})
            if choice is not None:
                info["ai"] = choice
            if choice == "arc":
                arc_ok, info["uncertain"] = True, False
                info["arc"] = {"centre": np.asarray(centre).tolist(), "radius": round(float(radius), 4),
                               "sweep_deg": round(abs(float(chain["turn_deg"])), 2), "evidence": "ai"}
    if arc_ok:
        info["decision"] = "arc"
    elif shift <= float(cfg["max_corner_shift_m"]):
        info["decision"] = "sharp"
    return info


def _pt(point):
    from shapely.geometry import Point

    return Point(float(point[0]), float(point[1]))


def _near_evidence(points: np.ndarray, evidence_xy: np.ndarray | None, band: float) -> np.ndarray:
    """Evidence points within ``band`` of the polyline through ``points``."""
    if evidence_xy is None or not len(evidence_xy) or len(points) < 2:
        return np.empty((0, 2))
    import shapely

    evidence = np.asarray(evidence_xy, dtype=float)[:, :2]
    x0, y0 = points.min(axis=0) - band
    x1, y1 = points.max(axis=0) + band
    box = (evidence[:, 0] >= x0) & (evidence[:, 0] <= x1) & (evidence[:, 1] >= y0) & (evidence[:, 1] <= y1)
    evidence = evidence[box]
    if not len(evidence):
        return evidence
    distance = shapely.distance(LineString(points), shapely.points(evidence))
    return evidence[distance <= band]


def detect_arc_runs(xy: np.ndarray, settings: Mapping[str, object] | None = None,
                    evidence_xy: np.ndarray | None = None, photo_fn=None) -> list[dict]:
    """Curved runs of a ring (round corner / curved facade): consecutive vertices turning the same way by small angles
    whose vertices lie on one circle.  With facade points the circle must also fit them (``arc_max_rms_m``) clearly
    better than the straight chord polyline would (``arc_gain``); without points the facets must be uniform (a
    deliberately faceted arc, e.g. from a CAD import or a previous clean).  Returns
    ``{"vertices": [ring indices], "centre", "radius", "rms", "evidence": "points" | "facets"}``."""
    cfg = outline_clean_settings(settings)
    xy = np.asarray(xy, dtype=float)
    count = len(xy)
    if count < 5:
        return []
    turns = turn_angles(xy)
    lengths = edge_lengths(xy)
    small = (np.abs(turns) >= 1.0) & (np.abs(turns) <= float(cfg["arc_run_max_turn_deg"]))
    runs: list[list[int]] = []
    used: set[int] = set()
    for start in range(count):
        if start in used or not small[start] or (small[start - 1] and np.sign(turns[start - 1]) == np.sign(turns[start])):
            continue
        run = [start]
        cursor = (start + 1) % count
        while small[cursor] and np.sign(turns[cursor]) == np.sign(turns[start]) and cursor not in run and len(run) < count:
            run.append(cursor)
            cursor = (cursor + 1) % count
        used.update(run)
        runs.append(run)
    out: list[dict] = []
    for run in runs:
        # the run's turning vertices lie on the arc; the first and the last are its tangent points
        if len(run) < 3:
            continue
        indices = run
        points = xy[indices]
        facets = len(indices) - 1
        circle = fit_circle(points)
        if circle is None:
            continue
        centre, radius, rms = circle
        sweep = abs(float(sum(turns[i] for i in run)))
        if radius < float(cfg["arc_min_radius_m"]) or radius * math.radians(sweep) < float(cfg["arc_min_length_m"]):
            continue
        if rms > float(cfg["arc_max_rms_m"]):
            continue
        evidence = _near_evidence(points, evidence_xy, float(cfg["evidence_band_m"]))
        kind = None
        if len(evidence) >= 8 and facets >= int(cfg["arc_min_segments"]):
            circle_rms = float(np.sqrt(np.mean((np.linalg.norm(evidence - centre, axis=1) - radius) ** 2)))
            import shapely

            poly_rms = float(np.sqrt(np.mean(shapely.distance(LineString(points[[0, -1]]), shapely.points(evidence)) ** 2)))
            if circle_rms <= float(cfg["arc_max_rms_m"]) * 2 and circle_rms <= float(cfg["arc_gain"]) * max(poly_rms, 1e-6):
                kind = "points"
        if kind is None and facets >= int(cfg["arc_run_min_facets"]):
            inner_turns = np.abs(turns[run[1:-1]])
            run_lengths = lengths[indices[:-1]]
            uniform = (np.std(inner_turns) <= float(cfg["arc_run_uniformity"]) * np.mean(inner_turns)
                       and np.std(run_lengths) <= float(cfg["arc_run_uniformity"]) * np.mean(run_lengths))
            if uniform:
                kind = "facets"
        if kind is not None and photo_fn is not None:
            from samcloud.buildings.corner_photos import photo_verdict

            mid = len(indices) // 2
            chord = points[-1] - points[0]
            # the sharp corner of the run: intersection of the tangents at its ends (fallback: the run's middle vertex)
            corner = _intersect(_line_through(xy[(indices[0] - 1) % count], points[0]), _line_through(points[-1], xy[(indices[-1] + 1) % count]))
            corner = points[mid] if corner is None or float(np.linalg.norm(chord)) < 1e-6 else corner
            try:
                verdict = photo_verdict(photo_fn(corner, {"centre": np.asarray(centre).tolist(), "radius": float(radius)}))
            except Exception:  # noqa: BLE001
                verdict = "none"
            if verdict == "sharp":
                continue  # the photos see a sharp corner: no arc
            if verdict == "arc" and kind == "facets":
                kind = "photo+facets"
        if kind is None:
            continue
        out.append({"vertices": indices, "centre": centre, "radius": float(radius), "rms": float(rms), "evidence": kind,
                    "ccw": bool(turns[run[0]] > 0), "sweep_deg": float(sweep)})
    return out


def rebuild_arcs(xy: np.ndarray, runs: list[dict], cfg: Mapping[str, object]) -> tuple[np.ndarray, list[dict]]:
    """Replace every curved run by uniform facets on its circle (ends kept); returns (ring, arc records)."""
    xy = np.asarray(xy, dtype=float)
    count = len(xy)
    replace: dict[int, np.ndarray] = {}
    drop: set[int] = set()
    arcs = []
    for run in runs:
        indices = run["vertices"]
        first, last = indices[0], indices[-1]
        facets = _arc_points(np.asarray(run["centre"]), run["radius"], xy[first], xy[last], 1.0 if run["ccw"] else -1.0,
                             float(cfg["arc_facet_deg"]))
        # keep the bounding vertices where they are (they join the straight neighbours); facets in between
        replace[first] = np.vstack([xy[first][None, :], facets[1:-1]])
        drop.update(indices[1:-1])
        arcs.append({"centre": np.asarray(run["centre"]).round(4).tolist(), "radius": round(run["radius"], 4),
                     "sweep_deg": round(run["sweep_deg"], 2), "start": xy[first].round(4).tolist(),
                     "end": xy[last].round(4).tolist(), "ccw": run["ccw"], "evidence": run["evidence"]})
    result = []
    for index in range(count):
        if index in drop:
            continue
        if index in replace:
            result.extend(replace[index])
        else:
            result.append(xy[index])
    return np.asarray(result, dtype=float), arcs


# ------------------------------------------------------------------------------------------------ steps

def merge_kinks(xy: np.ndarray, cfg: Mapping[str, object], arcs: Sequence[dict] = ()) -> tuple[np.ndarray, int]:
    """Merge nearly collinear neighbours into one straight edge (length-weighted line through both); vertices on an
    evidenced arc are no kinks."""
    xy = np.asarray(xy, dtype=float)
    merged = 0
    for _round in range(len(xy)):
        kinks = find_kinks(xy, angle_deg=float(cfg["kink_angle_deg"]), offset_m=float(cfg["kink_offset_m"]),
                           min_turn_deg=float(cfg["collinear_deg"]), min_edge_m=0.0)
        lengths = edge_lengths(xy)
        kinks = [k for k in kinks if min(lengths[k - 1], lengths[k]) >= float(cfg["short_m"]) * 0.5
                 and not point_on_arcs(xy[k], arcs, 0.02)]
        if not kinks or len(xy) <= 3:
            break
        index = kinks[0]
        count = len(xy)
        a, b, c = xy[index - 1], xy[index], xy[(index + 1) % count]
        # the line through both edges (endpoints weighted by the edge lengths) replaces them; the outer vertices move
        # onto the intersections with their other neighbours
        la, lb = float(np.linalg.norm(b - a)), float(np.linalg.norm(c - b))
        points = np.vstack([a, b, b, c])
        weights = np.array([la, la, lb, lb])
        centre = np.average(points, axis=0, weights=weights)
        u, s, vt = np.linalg.svd((points - centre) * np.sqrt(weights)[:, None])
        direction = vt[0]
        line = (centre, direction / np.linalg.norm(direction))
        previous = _line_through(xy[index - 2], xy[index - 1])
        following = _line_through(c, xy[(index + 2) % count])
        new_a = _intersect(previous, line) if count > 4 else None
        new_c = _intersect(line, following) if count > 4 else None
        new_a = a if new_a is None or np.linalg.norm(new_a - a) > float(cfg["kink_offset_m"]) * 2 else new_a
        new_c = c if new_c is None or np.linalg.norm(new_c - c) > float(cfg["kink_offset_m"]) * 2 else new_c
        result = [p for p in xy]
        result[index - 1] = new_a
        result[(index + 1) % count] = new_c
        result.pop(index)
        xy = np.asarray(result, dtype=float)
        merged += 1
    return xy, merged


def resolve_corners(xy: np.ndarray, cfg: Mapping[str, object], evidence_xy: np.ndarray | None = None,
                    arcs: list[dict] | None = None, photo_fn=None) -> tuple[np.ndarray, list[dict], list[dict], list[dict]]:
    """Replace every corner chain by a sharp corner or a uniform arc: (ring, sharp list, arcs, uncertain candidates)."""
    xy = np.asarray(xy, dtype=float)
    sharp: list[dict] = []
    arcs = list(arcs or [])
    candidates: list[dict] = []
    for _round in range(len(xy)):
        chains = find_corner_chains(xy, cfg)
        if not chains:
            break
        # skip chains already rebuilt as arcs (their facets are uniform and evidenced)
        chains = [chain for chain in chains if not _on_arc(chain_points(xy, chain), arcs)]
        if not chains:
            break
        chain = chains[0]
        decision = decide_corner(xy, chain, cfg, evidence_xy, photo_fn)
        count = len(xy)
        edges = chain["edges"]
        drop = [(edge + 1) % count for edge in edges[:-1]]  # inner vertices of the run
        first, last = edges[0], (edges[-1] + 1) % count
        if decision["decision"] == "sharp":
            corner = np.asarray(decision["corner"], dtype=float)
            if decision["uncertain"]:
                candidates.append({"corner": corner.round(3).tolist(), "rms_arc": decision["rms_arc"],
                                   "rms_sharp": decision["rms_sharp"], "turn_deg": decision["turn_deg"], "photo": decision.get("photo")})
            # the chain's vertices (first .. last) collapse into the one corner point
            result = [corner if i == first else xy[i] for i in range(count) if i == first or (i not in drop and i != last)]
            if len(result) < 3:
                break
            sharp.append({"corner": corner.round(3).tolist(), "turn_deg": decision["turn_deg"], "kind": decision["kind"],
                          "removed_vertices": len(edges)})
            xy = np.asarray(result, dtype=float)
        elif decision["decision"] == "arc":
            arc = decision["arc"]
            centre = np.asarray(arc["centre"], dtype=float)
            facets = _arc_points(centre, float(arc["radius"]), xy[first], xy[last], np.sign(decision["turn_deg"]),
                                 float(cfg["arc_facet_deg"]))
            result = []
            for i in range(count):
                if i == first:
                    result.extend(facets[:-1])
                elif i in drop:
                    continue
                else:
                    result.append(xy[i])
            arcs.append({**arc, "start": facets[0].round(4).tolist(), "end": facets[-1].round(4).tolist(),
                         "ccw": bool(decision["turn_deg"] > 0)})
            xy = np.asarray(result, dtype=float)
        else:
            break
    return xy, sharp, arcs, candidates


def _on_arc(points: np.ndarray, arcs: Sequence[dict], tolerance: float = 0.02) -> bool:
    for arc in arcs:
        centre = np.asarray(arc["centre"], dtype=float)
        if np.all(np.abs(np.linalg.norm(points - centre, axis=1) - float(arc["radius"])) <= tolerance):
            return True
    return False


def point_on_arcs(point, arcs: Sequence[dict] | None, tolerance: float = 0.03) -> bool:
    """True when ``point`` lies on one of the recorded outline arcs (within ``tolerance``)."""
    for arc in arcs or ():
        centre = np.asarray(arc.get("centre", (0.0, 0.0)), dtype=float)
        if abs(float(np.linalg.norm(np.asarray(point, dtype=float)[:2] - centre)) - float(arc.get("radius", 0.0))) <= tolerance:
            return True
    return False


def orthogonalize(xy: np.ndarray, cfg: Mapping[str, object], arcs: Sequence[dict] = ()) -> tuple[np.ndarray, int]:
    """Snap long edges within ``ortho_tol_deg`` of the dominant direction pair; vertices at the new intersections."""
    from samcloud.ortho.vector.regularize import dominant_direction

    xy = np.asarray(xy, dtype=float)
    count = len(xy)
    if count < 4:
        return xy, 0
    polygon = Polygon(xy)
    base = dominant_direction([polygon])
    tol = math.radians(float(cfg["ortho_tol_deg"]))
    lengths = edge_lengths(xy)
    lines = []
    snapped = 0
    for index in range(count):
        a, b = xy[index], xy[(index + 1) % count]
        vector = b - a
        angle = math.atan2(vector[1], vector[0])
        on_arc = point_on_arcs(a, arcs) and point_on_arcs(b, arcs)
        delta = (angle - base) % (math.pi / 2.0)
        delta = min(delta, math.pi / 2.0 - delta)
        if lengths[index] >= float(cfg["ortho_min_edge_m"]) and delta <= tol and not on_arc and delta > 1e-9:
            # rotate about the edge midpoint onto the nearest axis direction
            target = base + round((angle - base) / (math.pi / 2.0)) * (math.pi / 2.0)
            direction = np.array((math.cos(target), math.sin(target)))
            lines.append(((a + b) / 2.0, direction, True))
            snapped += 1
        else:
            lines.append((a, vector / max(float(np.linalg.norm(vector)), 1e-12), False))
    if not snapped:
        return xy, 0
    result = []
    for index in range(count):
        previous, current = lines[index - 1], lines[index]
        if not previous[2] and not current[2]:
            result.append(xy[index])
            continue
        point = _intersect((previous[0], previous[1]), (current[0], current[1]))
        if point is None or np.linalg.norm(point - xy[index]) > float(cfg["max_shift_m"]):
            return xy, 0
        result.append(point)
    return np.asarray(result, dtype=float), snapped


# ------------------------------------------------------------------------------------------------ guard + driver

def _drop_collinear_keep_arcs(xy: np.ndarray, cfg: Mapping[str, object], arcs: Sequence[dict]) -> np.ndarray:
    """:func:`drop_collinear` that never removes an arc facet vertex (their turns are small on purpose)."""
    if not arcs:
        return drop_collinear(xy, float(cfg["collinear_deg"]), float(cfg["collinear_m"]))
    keep = np.asarray([point_on_arcs(p, arcs, 0.01) for p in xy], dtype=bool)
    points = [np.asarray(p, dtype=float) for p in xy]
    changed = True
    while changed and len(points) > 3:
        changed = False
        for index in range(len(points)):
            if keep[index]:
                continue
            previous, current, following = points[index - 1], points[index], points[(index + 1) % len(points)]
            a, b = current - previous, following - current
            if np.linalg.norm(a) < 1e-6 or np.linalg.norm(b) < 1e-6:
                points.pop(index)
                keep = np.delete(keep, index)
                changed = True
                break
            turn = abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))))
            if turn < float(cfg["collinear_deg"]) or (turn > 165.0 and min(float(np.linalg.norm(a)), float(np.linalg.norm(b))) < 1.5):
                points.pop(index)
                keep = np.delete(keep, index)
                changed = True
                break
    return np.asarray(points, dtype=float)


def _mean_shift(before: Polygon, after: Polygon) -> float:
    return float(before.symmetric_difference(after).area / max(before.length, 1e-9))


def _max_shift(before: Polygon, after: Polygon) -> float:
    ring = before.exterior
    return max((ring.distance(_pt(p)) for p in np.asarray(after.exterior.coords)[:-1]), default=0.0)


def _fit(polygon: Polygon, evidence_xy: np.ndarray | None) -> float | None:
    if evidence_xy is None or not len(evidence_xy):
        return None
    import shapely

    points = shapely.points(np.asarray(evidence_xy, dtype=float)[:, :2])
    return float(np.mean(shapely.distance(polygon.exterior, points)))


def _valid(xy: np.ndarray) -> Polygon | None:
    if len(xy) < 3 or not np.all(np.isfinite(xy)):
        return None
    polygon = Polygon(xy)
    if not polygon.is_valid or polygon.is_empty or polygon.area <= 1e-6:
        return None
    return polygon


def rectangle_of(polygon: Polygon, settings: Mapping[str, object] | None = None, evidence_xy: np.ndarray | None = None,
                 photo_fn=None) -> Polygon | None:
    """The rectangle of an outline that IS a rectangle within the tolerance (area IoU >= ``rectangle_iou`` and
    Hausdorff distance <= ``rectangle_hausdorff_m`` to its minimum rotated rectangle): noise, bevels and short corner chains
    vanish, the corners become sharp right angles.  An outline with holes or an evidenced curved run (``detect_arc_runs``,
    points / photos) is not a rectangle.  None when it is not one."""
    cfg = outline_clean_settings(settings)
    if polygon is None or polygon.is_empty or not isinstance(polygon, Polygon) or len(polygon.interiors):
        return None
    rect = polygon.minimum_rotated_rectangle
    if not isinstance(rect, Polygon) or rect.area <= 1e-6:
        return None
    tolerance = float(cfg["rectangle_hausdorff_m"])
    fitted = Polygon(_robust_rectangle(polygon, np.asarray(rect.exterior.coords, dtype=float)[:-1, :2], 2.0 * tolerance))
    if not fitted.is_valid or fitted.area <= 1e-6:
        return None
    iou = float(polygon.intersection(fitted).area / max(polygon.union(fitted).area, 1e-9))
    if iou < float(cfg["rectangle_iou"]):
        return None
    if polygon.hausdorff_distance(fitted) > tolerance:
        # noise, a slightly skewed facade (a degree) and bevelled raster corners: allowed when no point lies further than
        # max_corner_shift_m from the fitted rectangle and at most 10 % of the outline further than twice the tolerance
        line = polygon.exterior
        samples = [line.interpolate(d) for d in np.arange(0.0, line.length, 0.1)]
        far = np.asarray([fitted.exterior.distance(q) for q in samples])
        if not len(far) or float(far.max()) > float(cfg["max_corner_shift_m"]) or float(np.mean(far > 2.0 * tolerance)) > 0.10:
            return None
    try:
        if detect_arc_runs(drop_collinear(ring_xy(polygon), float(cfg["collinear_deg"]), float(cfg["collinear_m"])), cfg, evidence_xy, photo_fn):
            return None  # a measured round corner / curved facade stays
    except Exception:  # noqa: BLE001 - no arc decision: keep the outline as it is
        return None
    coords = np.asarray(fitted.exterior.coords, dtype=float)[:-1, :2]
    out = Polygon(coords)
    if not out.is_valid or out.area <= 0:
        return None
    return out if out.exterior.is_ccw else Polygon(coords[::-1])


def _robust_rectangle(polygon: Polygon, corners: np.ndarray, tolerance: float) -> np.ndarray:
    """The rectangle in the orientation of the minimum rotated rectangle whose four sides lie at the MEDIAN position of
    the outline points next to them (noise and outliers do not push the sides out; bevels further than ``tolerance``
    from a side do not count)."""
    u = corners[1] - corners[0]
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    v = np.array((-u[1], u[0]))
    line = polygon.exterior
    samples = np.asarray([line.interpolate(d).coords[0] for d in np.arange(0.0, line.length, 0.05)], dtype=float)[:, :2]
    a, b = samples @ u, samples @ v
    ca, cb = corners @ u, corners @ v
    sides = {"a0": float(ca.min()), "a1": float(ca.max()), "b0": float(cb.min()), "b1": float(cb.max())}
    values = {key: [] for key in sides}
    for x, y in zip(a, b):
        distances = {"a0": abs(x - sides["a0"]), "a1": abs(x - sides["a1"]), "b0": abs(y - sides["b0"]), "b1": abs(y - sides["b1"])}
        key = min(distances, key=distances.get)
        if distances[key] <= max(tolerance, 0.05):
            values[key].append(x if key.startswith("a") else y)
    fitted = {key: (float(np.median(values[key])) if values[key] else sides[key]) for key in sides}
    out = [fitted["a0"] * u + fitted["b0"] * v, fitted["a1"] * u + fitted["b0"] * v, fitted["a1"] * u + fitted["b1"] * v,
           fitted["a0"] * u + fitted["b1"] * v]
    return np.asarray(out, dtype=float)


def clean_outline(polygon: Polygon, settings: Mapping[str, object] | None = None, *,
                  evidence_xy: np.ndarray | None = None, photo_fn=None) -> tuple[Polygon, dict]:
    """Straight facades, sharp corners (or evidenced arcs) and right angles; returns (polygon, report).

    Holes of the polygon are kept unchanged; only the exterior ring is cleaned.  Never raises."""
    cfg = outline_clean_settings(settings)
    report: dict = {"applied": False, "reason": "", "kinks_merged": 0, "corners_sharpened": 0, "arcs": [], "candidates": [],
                    "ortho_snapped": 0}
    if not cfg["enabled"]:
        report["reason"] = "disabled"
        return polygon, report
    try:
        if polygon is None or polygon.is_empty or not isinstance(polygon, Polygon):
            report["reason"] = "no polygon"
            return polygon, report
        source = ring_xy(polygon)
        base = drop_collinear(source, float(cfg["collinear_deg"]), float(cfg["collinear_m"]))
        report["vertices_before"] = int(len(source))
        base_fit = _fit(polygon, evidence_xy)
        attempts = (("kinks", "corners", "ortho"), ("kinks", "corners"), ("corners",), ())
        for steps in attempts:
            xy = base.copy()
            kinks = sharp = ortho = 0
            arcs: list[dict] = []
            candidates: list[dict] = []
            sharp_list: list[dict] = []
            if steps:  # evidenced curved runs first: they are neither kinks nor corner chains
                xy, arcs = rebuild_arcs(xy, detect_arc_runs(xy, cfg, evidence_xy, photo_fn), cfg)
            if "kinks" in steps:
                xy, kinks = merge_kinks(xy, cfg, arcs)
            if "corners" in steps:
                xy, sharp_list, arcs, candidates = resolve_corners(xy, cfg, evidence_xy, arcs, photo_fn)
                sharp = len(sharp_list)
                xy = _drop_collinear_keep_arcs(xy, cfg, arcs)
            if "kinks" in steps:
                xy, more = merge_kinks(xy, cfg, arcs)
                kinks += more
            if "ortho" in steps:
                xy, ortho = orthogonalize(xy, cfg, arcs)
                xy = _drop_collinear_keep_arcs(xy, cfg, arcs)
            cleaned = _valid(xy)
            if cleaned is None:
                continue
            mean_shift, max_shift = _mean_shift(polygon, cleaned), _max_shift(polygon, cleaned)
            fit = _fit(cleaned, evidence_xy)
            if mean_shift > float(cfg["max_mean_shift_m"]) or max_shift > float(cfg["max_shift_m"]):
                continue
            if base_fit is not None and fit is not None and fit > base_fit + float(cfg["max_fit_increase_m"]):
                continue
            result = Polygon(cleaned.exterior.coords, [list(ring.coords) for ring in polygon.interiors])
            if not result.is_valid:
                result = cleaned
            rectangle = None if arcs or len(xy) <= 4 else rectangle_of(result, cfg, evidence_xy, photo_fn)
            if rectangle is not None and (base_fit is None or (_fit(rectangle, evidence_xy) or 0.0) <= base_fit + float(cfg["max_fit_increase_m"])):
                # What is still left of noise / bevels on an outline that IS a rectangle: the rectangle
                result, xy, steps = rectangle, np.asarray(rectangle.exterior.coords)[:-1, :2], tuple(steps) + ("rectangle",)
                mean_shift, max_shift = _mean_shift(polygon, result), _max_shift(polygon, result)
                fit = _fit(result, evidence_xy)
            report.update({"applied": bool(steps) and bool(kinks or sharp or ortho or arcs or len(xy) != len(source) or "rectangle" in steps),
                           "steps": list(steps), "kinks_merged": int(kinks), "corners_sharpened": int(sharp),
                           "arcs": arcs, "candidates": candidates, "ortho_snapped": int(ortho),
                           "vertices_after": int(len(xy)), "mean_shift_m": round(mean_shift, 4),
                           "max_shift_m": round(max_shift, 4),
                           "fit_before_m": None if base_fit is None else round(base_fit, 4),
                           "fit_after_m": None if fit is None else round(fit, 4),
                           "sharp": sharp_list[:20], "photo_evidence": "views" if photo_fn is not None else "none"})
            return result, report
        report["reason"] = "every cleaning step broke the guard"
        return polygon, report
    except Exception as exc:  # noqa: BLE001 - the outline stays as it was
        report["reason"] = f"outline clean failed: {type(exc).__name__}: {exc}"
        return polygon, report


NOTCH_WIDTH_M = 0.6        # notches / spikes of the outline narrower than this ...
NOTCH_MAX_AREA_M2 = 2.0    # ... and smaller than this are generalised away (straight facade, clear edges) ...
NOTCH_POINT_SUPPORT = 15   # ... unless this many facade points lie in them, 0.15 m or more off the straightened outline (a measured jog)
NOTCH_SPIKE_MAX_M = 1.0    # a spike (outward piece) is only cut when shorter than this: a longer narrow piece is a real annex / oriel
NOTCH_COLLINEAR_M = 0.03   # new vertices of a closed notch this close to the line through their neighbours are dropped (original
                           # vertices, e.g. of an arc, always stay)
NOTCH_MAX_AREA_CHANGE = 0.03  # the cleaned outline may change the area by at most this share (else the outline stays)


def remove_notches(polygon: Polygon, evidence_xy: np.ndarray | None = None) -> tuple[Polygon, dict]:
    """Straight facades: notches and spikes narrower than ``NOTCH_WIDTH_M`` and smaller than ``NOTCH_MAX_AREA_M2`` are
    closed / cut off (mitred morphological closing then opening, so right-angled corners stay sharp), unless facade points
    (``evidence_xy``) back them; spikes only when shorter than ``NOTCH_SPIKE_MAX_M``.  Then, on the changed stretches only,
    vertices within ``NOTCH_COLLINEAR_M`` of their neighbours' line are dropped (the rest, e.g. arc vertices, stays).
    Without a notch the outline is returned unchanged.  Returns ``(polygon, report)``; the input
    stays when the result is invalid or changes the area by more than ``NOTCH_MAX_AREA_CHANGE``."""
    import shapely
    from shapely.ops import unary_union

    report: dict = {"notches": 0, "kept_by_points": 0, "vertices_before": max(len(polygon.exterior.coords) - 1, 0)}
    if polygon.is_empty or not polygon.is_valid or polygon.area <= 1.0:
        return polygon, report
    half = 0.5 * NOTCH_WIDTH_M
    closed = polygon.buffer(half, join_style=2, mitre_limit=5.0).buffer(-half, join_style=2, mitre_limit=5.0)
    opened = closed.buffer(-half, join_style=2, mitre_limit=5.0).buffer(half, join_style=2, mitre_limit=5.0)
    evidence = np.asarray(evidence_xy, dtype=float).reshape(-1, 2) if evidence_xy is not None and len(evidence_xy) else np.zeros((0, 2))
    result = polygon  # only the notches found are changed, the rest of the outline stays exactly where it was
    applied = []
    diff = polygon.symmetric_difference(opened)
    for piece in getattr(diff, "geoms", [diff]):
        if not isinstance(piece, Polygon) or piece.area < 0.05 or piece.area >= NOTCH_MAX_AREA_M2:
            continue  # buffer slivers along straight edges / real wings
        spike = polygon.covers(piece.representative_point())
        if spike:
            box = np.asarray(piece.minimum_rotated_rectangle.exterior.coords)
            if float(np.linalg.norm(np.diff(box, axis=0), axis=1).max()) >= NOTCH_SPIKE_MAX_M:
                report["kept_long_spikes"] = report.get("kept_long_spikes", 0) + 1
                continue
        if len(evidence):
            inside = shapely.contains_xy(piece.buffer(0.1), evidence[:, 0], evidence[:, 1])
            backed = int((shapely.distance(opened.boundary, shapely.points(evidence[inside])) >= 0.15).sum()) if inside.any() else 0
            if backed >= NOTCH_POINT_SUPPORT:
                report["kept_by_points"] += 1
                continue
        report["notches"] += 1
        applied.append(piece)
        grown = piece.buffer(0.01, join_style=2)
        result = result.difference(grown) if spike else unary_union([result, piece.buffer(0.005, join_style=2)])
    if not report["notches"]:
        return polygon, report  # nothing changed: the outline stays exactly as it was (a fine circle keeps all vertices)
    parts = [part for part in getattr(result, "geoms", [result]) if isinstance(part, Polygon) and not part.is_empty]
    if not parts:
        return polygon, report
    ring = np.asarray(Polygon(max(parts, key=lambda part: part.area).exterior).exterior.coords)[:-1]
    stretch = unary_union(applied).buffer(0.05)  # the changed stretches; vertices elsewhere (e.g. of an arc) always stay
    keep = [not stretch.covers(shapely.Point(point)) for point in ring]
    points = [(point, kept) for point, kept in zip(ring, keep)]
    changed = True
    while changed and len(points) > 3:  # merge only the new (notch) vertices that lie on the line of their neighbours
        changed = False
        for index, (point, kept) in enumerate(points):
            if kept:
                continue
            previous, following = points[index - 1][0], points[(index + 1) % len(points)][0]
            chord = following - previous
            length = float(np.linalg.norm(chord))
            offset = abs(float(chord[0] * (point[1] - previous[1]) - chord[1] * (point[0] - previous[0]))) / length if length > 1e-9 else 0.0
            if offset <= NOTCH_COLLINEAR_M:
                points.pop(index)
                changed = True
                break
    result = Polygon([point for point, _kept in points])
    if not isinstance(result, Polygon) or not result.is_valid or abs(result.area - polygon.area) > NOTCH_MAX_AREA_CHANGE * polygon.area:
        report["reason"] = "area changed too much: outline kept"
        return polygon, report
    report["vertices_after"] = len(result.exterior.coords) - 1
    return result, report


__all__ = ["DEFAULT_OUTLINE_CLEAN", "remove_notches", "chain_points", "clean_outline", "decide_corner", "detect_arc_runs", "drop_collinear", "edge_lengths",
           "find_corner_chains", "find_kinks", "fit_circle", "merge_kinks", "orthogonalize", "outline_clean_settings",
           "point_on_arcs", "rectangle_of", "resolve_corners", "ring_xy", "turn_angles"]
