# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Realism checks of the quality score (P1c): the photo measures of :mod:`samcloud.assistant.visual.realism` and the
point-cloud measures that were missing (furniture / kitchen fit, opening fit, seen-empty, facade fit, strict roof fit,
point fit of curbs / manholes / trees).

Every check here belongs to the ``realism`` group of :mod:`samcloud.assistant.quality.specs`.  The photo checks never
start a measurement on their own unless the scorecard was asked for photos (``compute_scorecard(..., photos=True)``):
they use the in-memory realism state (updated incrementally for an edited model) or a stored ``visual_mismatch.json``
of exactly this model, and are skipped otherwise.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from samcloud.assistant.quality.common import Skip, id_list, result
from samcloud.assistant.quality.model import Check

_MISSING = object()

# indoor classes (1-based classes.json[indoor] = the classified cloud's class ids)
DOOR_CLASS, WINDOW_CLASS, WALL_CLASS = 5, 6, 2
FURNITURE_CLASSES = (17, 18, 19)
# outdoor LAS codes
FACADE_CODES = (6, 104)  # building, window
CURB_CODE, MANHOLE_CODE = 74, 75
TREE_CODES = (5, 95)  # tree canopy, trunk

# furniture / kitchen fit
FIT_CELL_M = 0.05
FIT_IOU_GOOD, FIT_IOU_ZERO = 0.70, 0.25
FIT_DZ_GOOD, FIT_DZ_ZERO = 0.05, 0.30
FIT_MIN_POINTS = 40
# opening fit
OPENING_MIN_POINTS = 30
OPENING_TOL_M = 0.08
OPENING_ZERO_M = 0.40
# facade / roof
FACADE_NEAR_M = 1.0
FACADE_GOOD_M = 0.10
FACADE_ZERO_M = 0.35
ROOF_CELL_M = 0.5
ROOF_P90_GOOD_M = 0.12
ROOF_P90_ZERO_M = 0.30
ROOF_RMSE_LIMIT_M = 0.15


def _clamp(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def _ramp(error: float, good: float, zero: float) -> float:
    """1 up to ``good``, 0 from ``zero`` (linear in between)."""
    if not math.isfinite(error):
        return 0.0
    return _clamp(1.0 - (abs(error) - good) / max(zero - good, 1e-9))


# ------------------------------------------------------------------------------------------------------------ photos
def _kind_of(ctx: Any) -> str:
    fields = getattr(type(ctx), "__dataclass_fields__", {}) or {}
    if "plan" in fields:
        return "indoor"
    if "scene" in fields:
        return "outdoor"
    return "indoor" if "plan" in getattr(ctx, "__dict__", {}) else "outdoor"


def photo_result(ctx: Any) -> Any:
    """The realism result of the context's model (cached on the context) or raise :class:`Skip`."""
    cached = ctx.__dict__.get("_photo_realism", _MISSING)
    if cached is _MISSING:
        cached = None
        project = getattr(ctx, "project", None)
        if project is not None and getattr(ctx, "photos", None) is not False:
            from samcloud.assistant.visual import realism

            kind = _kind_of(ctx)
            native = getattr(ctx, "plan", None) if kind == "indoor" else getattr(ctx, "scene", None)
            try:
                cached = realism.realism_for(project, str(ctx.scope), kind, native, compute=getattr(ctx, "photos", None))
            except Exception as error:  # noqa: BLE001 - no photo measures: the photo checks are skipped
                ctx.notes.append(f"photo realism unavailable ({type(error).__name__})")
                cached = None
        ctx.__dict__["_photo_realism"] = cached
    if cached is None:
        raise Skip("no photo realism measured for this model (scorecard without photos)")
    return cached


def _worst(rows: list[tuple[str, float, str]], limit: int = 6) -> tuple[list[str], str]:
    rows = sorted(rows, key=lambda item: (item[1], item[0]))
    ids = [row[0] for row in rows]
    text = "; ".join(row[2] for row in rows[:limit])
    return ids, text


def _element_text(element: Any, measure: str) -> str:
    hot = next((item for item in element.hotspots if item.get("measure") == measure), None)
    if hot is None and element.hotspots:
        hot = element.hotspots[0]
    return str(hot.get("text")) if hot else f"{element.type} {element.id}"


def check_photo_depth(ctx: Any) -> Check:
    measured = photo_result(ctx)
    if measured.depth_score is None:
        raise Skip("no measured depth behind the model in the photos")
    check_id = f"{_kind_of(ctx)}.photo_depth"
    rows = []
    for element in measured.elements.values():
        offset = element.depth_offset
        if element.depth_score is None:
            continue
        if element.depth_score < 0.5 or (offset is not None and offset.consensus and offset.magnitude_m >= 0.10):
            rows.append((element.id, element.depth_score, _element_text(element, "depth")))
    ids, text = _worst(rows)
    details = (f"depth agreement {measured.depth_score * 100:.0f} % over {measured.views} photos"
               + (f"; worst: {text}" if text else "")
               + (" -- move faces onto the measured surfaces (several photos agree)" if rows else ""))
    return result(check_id, measured.depth_score, not rows and measured.depth_score >= 0.85, details, ids,
                  metrics={"depth": measured.depth_score, "views": measured.views, "elements": len(rows),
                           "seconds": measured.seconds, "sharp_views_digest": getattr(measured, "sharp_views_digest", "")})


def check_photo_edges(ctx: Any) -> Check:
    measured = photo_result(ctx)
    if measured.edge_score is None:
        raise Skip("no model edges visible in the photos")
    check_id = f"{_kind_of(ctx)}.photo_edges"
    rows = []
    for element in measured.elements.values():
        offset = element.edge_offset
        if offset is not None and offset.consensus and offset.magnitude_m >= 0.08:
            rows.append((element.id, element.edge_score if element.edge_score is not None else 0.0,
                         _element_text(element, "edges")))
    ids, text = _worst(rows)
    details = (f"{measured.edge_score * 100:.0f} % of the visible model edges lie on a parallel photo edge"
               + (f"; several photos agree on an offset: {text}" if text else ""))
    return result(check_id, measured.edge_score, not rows and measured.edge_score >= 0.6, details, ids,
                  metrics={"edges": measured.edge_score, "offset_elements": len(rows),
                           "sharp_views_digest": getattr(measured, "sharp_views_digest", "")})


def check_photo_silhouette(ctx: Any) -> Check:
    measured = photo_result(ctx)
    if measured.silhouette_score is None:
        raise Skip("no labelled photos")
    check_id = f"{_kind_of(ctx)}.photo_silhouette"
    rows = [(element.id, element.silhouette, _element_text(element, "silhouette"))
            for element in measured.elements.values()
            if element.silhouette is not None and element.silhouette < 0.4 and element.pixels >= 200]
    ids, text = _worst(rows)
    iou = ", ".join(f"{key} {value:.2f}" for key, value in sorted(measured.silhouette_iou.items()))
    details = (f"silhouette IoU against the photo labels ({measured.labelled_views} labelled photos): {iou}"
               + (f"; elements the photos label differently: {text}" if text else ""))
    return result(check_id, measured.silhouette_score, not rows and measured.silhouette_score >= 0.7, details, ids,
                  metrics={"iou": dict(measured.silhouette_iou), "labelled_views": measured.labelled_views,
                           "sharp_views_digest": getattr(measured, "sharp_views_digest", "")})


def _countable(element: Any) -> bool:
    return element.depth_score is not None and str(element.type) not in ("room", "terrain", "pavement")


def _seen_empty_check(ctx: Any, check_id: str, extra: list[tuple[str, str]], extra_total: int) -> Check:
    try:
        measured = photo_result(ctx)
    except Skip:
        measured = None
    rows: list[tuple[str, str]] = []
    total = 0
    if measured is not None:
        countable = [element for element in measured.elements.values() if _countable(element)]
        total += len(countable)
        for element in countable:
            if element.seen_empty:
                rows.append((element.id, _element_text(element, "seen_empty")))
    known = {row[0] for row in rows}
    rows.extend(row for row in extra if row[0] not in known)
    total = max(total, extra_total, len(rows))
    if total == 0:
        raise Skip("neither photo depth nor a free-space grid measured the model")
    score = _clamp(1.0 - 2.0 * len(rows) / total)
    details = ("no element stands in space the cameras saw as empty" if not rows else
               "; ".join(text for _id, text in rows[:6]) + " -- an element the cameras see through is wrong or too big: "
               "delete it, shrink it or move it where the points are")
    return result(check_id, score, not rows, details, [row[0] for row in rows],
                  metrics={"seen_empty": len(rows), "elements": total,
                           "sharp_views_digest": getattr(measured, "sharp_views_digest", "")})


def check_indoor_seen_empty(ctx: Any) -> Check:
    extra: list[tuple[str, str]] = []
    total = 0
    depth = _plan_depth(ctx)
    if depth is not None:
        from shapely.geometry import Polygon

        for item in ctx.plan.furniture:
            points = np.asarray(item.footprint or [], dtype=float)
            if len(points) < 3 or item.z_min is None or item.z_max is None:
                continue
            polygon = Polygon(points[:, :2])
            if not polygon.is_valid or polygon.area <= 0:
                continue
            low = float(item.z_min) - float(ctx.plan.floor_z)
            high = float(item.z_max) - float(ctx.plan.floor_z)
            total += 1
            share = depth.free_share(polygon, low + 0.05 * ctx.upm, high - 0.02 * ctx.upm)
            if share >= float(depth.settings.get("plan_empty_share", 0.8)):
                extra.append((str(item.id), f"{item.id} ({item.label}): {share * 100:.0f} % of its volume was crossed "
                                            "by camera rays (free-space grid)"))
    return _seen_empty_check(ctx, "indoor.seen_empty", extra, total)


def check_outdoor_seen_empty(ctx: Any) -> Check:
    return _seen_empty_check(ctx, "outdoor.seen_empty", [], 0)


def _plan_depth(ctx: Any) -> Any:
    cached = ctx.__dict__.get("_realism_plan_depth", _MISSING)
    if cached is not _MISSING:
        return cached
    value = None
    if getattr(ctx, "project", None) is not None:
        try:
            from samcloud.assistant.visual.model_geometry import _plan_frame
            from samcloud.bim.depth_evidence.plan_use import open_plan_depth

            value = open_plan_depth(ctx.project, _plan_frame(ctx.plan), float(ctx.plan.floor_z), ctx.upm)
        except Exception:  # noqa: BLE001 - the free-space grid is optional evidence
            value = None
    ctx.__dict__["_realism_plan_depth"] = value
    return value


# ----------------------------------------------------------------------------------------------- indoor point fit
def _cloud_points(ctx: Any) -> Any:
    from samcloud.assistant.quality.indoor_fit import _points

    return _points(ctx)


def _polygon_m(ctx: Any, ring: Any) -> Any:
    from samcloud.assistant.quality.common import polygon_of

    points = np.asarray(ring or [], dtype=float)
    if len(points) < 3:
        return None
    return polygon_of(points[:, :2] / ctx.upm)


def furniture_measures(ctx: Any) -> dict[str, dict[str, Any]]:
    """Per furniture id the measured fit against its classified points (cached on the context): footprint IoU,
    measured top height and depth, the model's values and the number of points."""
    cached = ctx.__dict__.get("_realism_furniture")
    if cached is not None:
        return cached
    import shapely

    from samcloud.assistant.quality.indoor_fit import rectangle_of
    from samcloud.assistant.quality.indoor_layout import _z_band

    points = _cloud_points(ctx)
    mask = np.isin(points.cls, FURNITURE_CLASSES)
    subset = points.subset(mask)
    storey = float(ctx.storey_height_m or 2.6)
    out: dict[str, dict[str, Any]] = {}
    for item in ctx.plan.furniture:
        polygon = _polygon_m(ctx, item.footprint)
        band = _z_band(ctx, item)
        if polygon is None or polygon.area < 0.02 or band is None:
            continue
        low, high = band
        x0, y0, x1, y1 = polygon.buffer(0.25).bounds
        index = subset.box(x0, x1, y0, y1)
        x, y, h = subset.x[index], subset.y[index], subset.h[index]
        instance = subset.instance[index]
        band_mask = (h >= max(0.02, low - 0.05)) & (h <= min(storey - 0.05, high + 0.30))
        x, y, h, instance = x[band_mask], y[band_mask], h[band_mask], instance[band_mask]
        inside = shapely.contains_xy(polygon, x, y) if len(x) else np.zeros(0, bool)
        entry: dict[str, Any] = {"label": str(item.label), "points": int(inside.sum()), "model_top_m": round(high, 3),
                                 "model_low_m": round(low, 3)}
        rectangle = rectangle_of(polygon)
        if rectangle is not None:
            entry["model_depth_m"] = round(rectangle[1], 3)
        if inside.sum() < FIT_MIN_POINTS:
            entry["iou"] = 0.0 if inside.sum() < 5 else None
            out[str(item.id)] = entry
            continue
        # the object's own points: the dominant instance inside the footprint when it explains most of them
        own = np.ones(len(x), dtype=bool)
        inst_inside = instance[inside]
        valid = inst_inside >= 0
        if valid.sum() >= 0.5 * len(inst_inside):
            values, counts = np.unique(inst_inside[valid], return_counts=True)
            dominant = values[int(np.argmax(counts))]
            if counts.max() >= 0.5 * len(inst_inside):
                own = instance == dominant
        px, py, ph = x[own], y[own], h[own]
        cells = np.unique(np.floor(np.column_stack([px, py]) / FIT_CELL_M).astype(np.int64), axis=0)
        bx0, by0, bx1, by1 = polygon.bounds
        gx = np.arange(math.floor(bx0 / FIT_CELL_M), math.ceil(bx1 / FIT_CELL_M))
        gy = np.arange(math.floor(by0 / FIT_CELL_M), math.ceil(by1 / FIT_CELL_M))
        if len(gx) * len(gy) > 400_000 or len(cells) == 0:
            out[str(item.id)] = entry
            continue
        mx, my = np.meshgrid(gx, gy, indexing="ij")
        centre = shapely.contains_xy(polygon, (mx + 0.5) * FIT_CELL_M, (my + 0.5) * FIT_CELL_M)
        model_cells = {(int(a), int(b)) for a, b in zip(mx[centre], my[centre])}
        point_cells = {(int(a), int(b)) for a, b in cells}
        union = len(model_cells | point_cells)
        entry["iou"] = round(len(model_cells & point_cells) / union, 3) if union else 0.0
        inside_own = shapely.contains_xy(polygon, px, py)
        top = float(np.percentile(ph[inside_own], 97)) if inside_own.sum() >= 10 else float(np.percentile(ph, 97))
        entry["top_m"] = round(top, 3)
        if rectangle is not None:
            angle = math.radians(rectangle[2])
            normal = np.array([-math.sin(angle), math.cos(angle)])
            across = np.column_stack([px, py]) @ normal
            entry["depth_m"] = round(float(np.percentile(across, 98) - np.percentile(across, 2)), 3)
        out[str(item.id)] = entry
    ctx.__dict__["_realism_furniture"] = out
    return out


def check_furniture_fit(ctx: Any) -> Check:
    from samcloud.assistant.quality.indoor_fit import cloud_of

    cloud_of(ctx)
    measures = furniture_measures(ctx)
    if not measures:
        raise Skip("no furniture with a footprint and a height")
    findings: list[dict[str, Any]] = []
    values, weights = [], []
    for item_id, entry in measures.items():
        parts: list[float] = []
        problems: list[str] = []
        iou = entry.get("iou")
        if iou is not None:
            parts.append(_clamp((iou - FIT_IOU_ZERO) / (FIT_IOU_GOOD - FIT_IOU_ZERO)))
            if iou < 0.45:
                problems.append("no points" if iou == 0.0 and entry["points"] < 5 else f"footprint IoU {iou:.2f}")
        if "top_m" in entry:
            dz = entry["model_top_m"] - entry["top_m"]
            parts.append(_ramp(dz, FIT_DZ_GOOD, FIT_DZ_ZERO))
            if abs(dz) > 0.10:
                problems.append(f"top {abs(dz) * 100:.0f} cm {'above' if dz > 0 else 'below'} its points")
        if "depth_m" in entry and "model_depth_m" in entry:
            dd = entry["model_depth_m"] - entry["depth_m"]
            parts.append(_ramp(dd, FIT_DZ_GOOD, FIT_DZ_ZERO))
            if abs(dd) > 0.10:
                problems.append(f"{abs(dd) * 100:.0f} cm {'deeper' if dd > 0 else 'shallower'} than its points")
        if not parts:
            continue
        score = float(np.mean(parts))
        values.append(score)
        weights.append(1.0)
        if problems:
            findings.append({"ids": [item_id], "score": round(score, 3), "problems": problems[:3],
                             "text": f"{item_id} ({entry.get('label')}): " + ", ".join(problems[:3])})
    if not values:
        raise Skip("no furniture measurable against its points")
    findings.sort(key=lambda item: item["score"])
    score = float(np.average(values, weights=weights))
    ids = [f["ids"][0] for f in findings]
    details = ("every furniture element fits its points (footprint, top height, depth)" if not findings else
               "; ".join(f["text"] for f in findings[:6]) + " -- fit footprint, top and depth to the points")
    return result("indoor.furniture_fit", score, not findings, details, ids,
                  metrics={"items": len(values), "bad": len(findings), "findings": findings[:20]})


def _wall_frame_m(ctx: Any, wall: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    a = np.asarray(wall.a, float) / ctx.upm
    b = np.asarray(wall.b, float) / ctx.upm
    axis = b - a
    length = float(np.linalg.norm(axis))
    axis = axis / length if length > 0 else np.array([1.0, 0.0])
    normal = np.array([-axis[1], axis[0]])
    return a, axis, normal, length, float(wall.thickness) / ctx.upm


def check_opening_fit(ctx: Any) -> Check:
    from samcloud.assistant.quality.indoor_fit import cloud_of

    cloud_of(ctx)
    points = _cloud_points(ctx)
    openings = [opening for opening in ctx.plan.openings if opening.host_wall_id and opening.host_wall_id in ctx.wall_by_id]
    if not openings:
        raise Skip("no openings with a host wall")
    structure = points.subset(np.isin(points.cls, (DOOR_CLASS, WINDOW_CLASS, WALL_CLASS)))
    findings: list[dict[str, Any]] = []
    values: list[float] = []
    windows_measured = 0
    for opening in openings:
        wall = ctx.wall_by_id[opening.host_wall_id]
        origin, axis, normal, length, thickness = _wall_frame_m(ctx, wall)
        centre = np.asarray(opening.center, float)[:2] / ctx.upm
        s_model = float((centre - origin) @ axis)
        width = float(opening.width_m)
        sill, head = float(opening.sill_m or 0.0), float(opening.head_m or 2.0)
        reach = 0.7
        ends = [origin + axis * (s_model - width / 2 - reach), origin + axis * (s_model + width / 2 + reach)]
        half = thickness / 2.0 + 0.15
        corners = np.array([e + normal * sign * half for e in ends for sign in (-1, 1)])
        index = structure.box(float(corners[:, 0].min()), float(corners[:, 0].max()), float(corners[:, 1].min()),
                              float(corners[:, 1].max()))
        rel = np.column_stack([structure.x[index], structure.y[index]]) - origin
        along, across = rel @ axis, rel @ normal
        h, cls = structure.h[index], structure.cls[index]
        near = (np.abs(across) <= half) & (along >= s_model - width / 2 - reach) & (along <= s_model + width / 2 + reach)
        kind_class = WINDOW_CLASS if str(opening.kind) == "window" else DOOR_CLASS
        own = near & (cls == kind_class)
        problems: list[str] = []
        measured: dict[str, float] = {}
        if own.sum() >= OPENING_MIN_POINTS:
            s = along[own]
            z = h[own]
            s0, s1 = float(np.percentile(s, 3)), float(np.percentile(s, 97))
            measured = {"centre": (s0 + s1) / 2, "width": s1 - s0, "sill": float(np.percentile(z, 3)),
                        "head": float(np.percentile(z, 97)), "source": 1.0}
        else:
            # the hole in the wall points between sill and head
            band = near & (cls == WALL_CLASS) & (h >= sill + 0.1) & (h <= head - 0.1)
            if band.sum() >= OPENING_MIN_POINTS:
                stations = np.arange(s_model - width / 2 - reach, s_model + width / 2 + reach, 0.05)
                occupied = np.zeros(len(stations), bool)
                bins = np.clip(((along[band] - stations[0]) / 0.05).astype(int), 0, len(stations) - 1)
                counts = np.bincount(bins, minlength=len(stations))
                occupied = counts >= 2
                middle = int(np.clip(round((s_model - stations[0]) / 0.05), 0, len(stations) - 1))
                if not occupied[middle]:
                    left = middle
                    while left > 0 and not occupied[left - 1]:
                        left -= 1
                    right = middle
                    while right < len(stations) - 1 and not occupied[right + 1]:
                        right += 1
                    if left > 0 and right < len(stations) - 1:
                        s0, s1 = stations[left], stations[right] + 0.05
                        measured = {"centre": (s0 + s1) / 2, "width": s1 - s0, "source": 0.0}
                else:
                    problems.append("the wall points continue where the opening is")
                    values.append(0.3)
        if measured:
            parts = [_ramp(measured["centre"] - s_model, OPENING_TOL_M, OPENING_ZERO_M),
                     _ramp(measured["width"] - width, OPENING_TOL_M + 0.02, OPENING_ZERO_M)]
            if abs(measured["centre"] - s_model) > 0.10:
                problems.append(f"{abs(measured['centre'] - s_model) * 100:.0f} cm off along the wall")
            if abs(measured["width"] - width) > 0.12:
                problems.append(f"width {width:.2f} m, points {measured['width']:.2f} m")
            if "sill" in measured and str(opening.kind) == "window":
                windows_measured += 1
                parts.append(_ramp(measured["sill"] - sill, 0.10, 0.45))
                parts.append(_ramp(measured["head"] - head, 0.10, 0.45))
                if abs(measured["sill"] - sill) > 0.15:
                    problems.append(f"sill {sill:.2f} m, points {measured['sill']:.2f} m")
                if abs(measured["head"] - head) > 0.15:
                    problems.append(f"head {head:.2f} m, points {measured['head']:.2f} m")
            values.append(float(np.mean(parts)))
        if problems:
            findings.append({"ids": [str(opening.id)], "kind": str(opening.kind), "problems": problems[:3],
                             "text": f"{opening.id} ({opening.kind}): " + ", ".join(problems[:3])})
    if not values:
        raise Skip("no opening measurable against door / window points or wall holes")
    score = float(np.mean(values))
    ids = [f["ids"][0] for f in findings]
    details = ("doors and windows sit where their points / wall holes are" if not findings else
               "; ".join(f["text"] for f in findings[:6]) + " -- move / resize the openings to their points")
    return result("indoor.opening_fit", score, not findings, details, ids,
                  metrics={"openings": len(values), "bad": len(findings), "findings": findings[:20],
                           "windows": sum(str(o.kind) == "window" for o in ctx.plan.openings),
                           "windows_measured": windows_measured})


# ---------------------------------------------------------------------------------------------- outdoor point fit
def _outdoor_points(cloud: Any, x0: float, x1: float, y0: float, y1: float, codes: tuple[int, ...]) -> np.ndarray:
    from samcloud.assistant.quality.outdoor_fit import _points

    xyz, _classes = _points(cloud, x0, x1, y0, y1, codes)
    return xyz


def _facade_areas(vertices: np.ndarray, walls: np.ndarray, xyz: np.ndarray) -> tuple[float, float, list[float]]:
    """(good wall area, weighted bad wall area, |offsets|) of the wall triangles against the facade points ``xyz``."""
    good_area = bad_area = 0.0
    distances: list[float] = []
    for tri in walls:
        a, b, c = vertices[tri]
        normal = np.cross(b - a, c - a)
        area = float(np.linalg.norm(normal)) / 2.0
        if area < 0.5 or abs(normal[2]) > 0.3 * np.linalg.norm(normal):
            continue
        normal = normal / np.linalg.norm(normal)
        box_lo = np.minimum(np.minimum(a, b), c) - FACADE_NEAR_M
        box_hi = np.maximum(np.maximum(a, b), c) + FACADE_NEAR_M
        near = np.all((xyz >= box_lo) & (xyz <= box_hi), axis=1)
        local = xyz[near]
        if len(local) < 15:
            continue
        d = (local - a) @ normal
        close = np.abs(d) <= FACADE_NEAR_M
        local, d = local[close], d[close]
        if len(local) < 15:
            continue
        # inside the triangle (barycentric in its plane)
        v0, v1 = b - a, c - a
        rel = local - a
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        d20, d21 = rel @ v0, rel @ v1
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-12:
            continue
        w1 = (d11 * d20 - d01 * d21) / den
        w2 = (d00 * d21 - d01 * d20) / den
        inside = (w1 >= -0.05) & (w2 >= -0.05) & (w1 + w2 <= 1.05)
        if inside.sum() < 15:
            continue
        # the facade plane = the dominant layer of points (balconies / reveals are secondary)
        offset = float(np.median(d[inside]))
        distances.append(abs(offset))
        if abs(offset) <= FACADE_GOOD_M:
            good_area += area
        else:
            bad_area += area * (1.0 - _ramp(offset, FACADE_GOOD_M, FACADE_ZERO_M))
    return good_area, bad_area, distances


ROOF_ABOVE_M = 0.3  # Roof cells more than this above their points count as "roof above its points"


def parapet_zone(parapets) -> Any:
    """The plan area of parapets (``[(start xy, end xy, width m)]``) plus a quarter cell on each side: the parapet top is
    no roof, so the roof checks leave these cells out (a roof at the roof level beside a parapet is right)."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    parts = []
    for start, end, width in parapets:
        line = LineString([tuple(start)[:2], tuple(end)[:2]])
        if line.length > 0.05:
            parts.append(line.buffer(max(float(width or 0.0), 0.6) / 2.0 + ROOF_CELL_M / 2.0, cap_style=2))  # DSM band >= 0.6 m
    return unary_union(parts) if parts else None


def scene_parapets(ctx: Any) -> dict[str, list]:
    """``{building id: [(start, end, width)]}`` of the IfcWall PARAPET elements of the scene (``building_id`` set)."""
    found: dict[str, list] = {}
    for wall in ctx.of("wall"):
        if str(getattr(wall, "predefined_type", "") or "").upper() != "PARAPET" or not getattr(wall, "building_id", None):
            continue
        params = wall.params
        start, end = getattr(params, "start", None), getattr(params, "end", None)
        if start is None or end is None:
            continue
        found.setdefault(str(wall.building_id), []).append((start, end, float(getattr(params, "thickness", 0.1) or 0.1)))
    return found


def mesh_fit_metrics(vertices: np.ndarray, triangles: np.ndarray, roles: np.ndarray, xyz: np.ndarray, classes: np.ndarray,
                     outline=None, exclude=None, facade: bool = True) -> dict[str, Any]:
    """The fit of one building mesh against its points, with the rules of ``roof_fit_strict`` (0.5 m cells, q90 of
    the roof points, eaves included), ``roof_above_points`` and ``facade_fit``: ``roof_p90_m``, ``roof_rmse_m``,
    ``roof_above_share`` (share of the measured roof cells whose model roof lies more than ``ROOF_ABOVE_M`` above the
    points), ``roof_missing_share`` (measured roof cells inside ``outline`` without a model roof) and
    ``facade_good_share``.  Cells inside ``exclude`` (the parapets, :func:`parapet_zone`) are no roof cells.  None values
    where nothing is measurable."""
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from samcloud.assistant.quality.outdoor_fit import ROOF_CODES, _grid_max, _raster_roof

    vertices, triangles, roles = np.asarray(vertices, float), np.asarray(triangles, int), np.asarray(roles)
    xyz, classes = np.asarray(xyz, float).reshape(-1, 3), np.asarray(classes).reshape(-1)
    metrics: dict[str, Any] = {"roof_p90_m": None, "roof_rmse_m": None, "roof_above_share": None, "roof_missing_share": None,
                               "facade_good_share": None}
    roof = triangles[roles == 2]
    if len(roof):
        tops = [Polygon(vertices[t][:, :2]) for t in roof]
        model_outline = unary_union([p for p in tops if p.is_valid and p.area > 1e-6])
        region = model_outline if outline is None else unary_union([model_outline, outline])
        x0, y0, x1, y1 = region.bounds
        origin = np.array([x0, y0])
        shape = (max(1, int(math.ceil((x1 - x0) / ROOF_CELL_M))), max(1, int(math.ceil((y1 - y0) / ROOF_CELL_M))))
        model = _raster_roof(vertices, roof, origin, ROOF_CELL_M, shape)
        on_roof = np.isin(classes, np.asarray(ROOF_CODES, dtype=classes.dtype)) if len(classes) else np.zeros(0, bool)
        roof_xyz = xyz[on_roof]
        measured = _grid_max(roof_xyz[:, :2], roof_xyz[:, 2], origin, ROOF_CELL_M, shape, q=90.0)
        ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
        cx, cy = origin[0] + (ii + 0.5) * ROOF_CELL_M, origin[1] + (jj + 0.5) * ROOF_CELL_M
        inside = shapely.contains_xy(model_outline, cx, cy)
        if exclude is not None and not exclude.is_empty:
            inside &= ~shapely.contains_xy(exclude, cx, cy)
        both = inside & np.isfinite(model) & np.isfinite(measured)
        if both.sum() >= 8:
            dz = np.clip(measured[both] - model[both], -3.0, 3.0)
            metrics.update(roof_p90_m=round(float(np.percentile(np.abs(dz), 90)), 3), roof_rmse_m=round(float(np.sqrt(np.mean(dz ** 2))), 3),
                           roof_above_share=round(float(np.mean(dz < -ROOF_ABOVE_M)), 3))
        if outline is not None:
            within = shapely.contains_xy(outline, cx, cy) & np.isfinite(measured)
            if within.sum() >= 8:
                metrics["roof_missing_share"] = round(float(np.mean(~np.isfinite(model[within]))), 3)
    walls = triangles[roles == 1] if facade else triangles[:0]  # ``facade=False``: roof metrics only (fast)
    facade_xyz = xyz[np.isin(classes, np.asarray(FACADE_CODES, dtype=classes.dtype))] if len(classes) else xyz[:0]
    if len(walls) and len(facade_xyz) >= 50:
        good, bad, _distances = _facade_areas(vertices, walls, facade_xyz)
        if good + bad > 0:
            metrics["facade_good_share"] = round(good / (good + bad), 3)
    return metrics


def check_facade_fit(ctx: Any) -> Check:
    from samcloud.assistant.quality.outdoor_fit import _mesh, cloud_of

    cloud = cloud_of(ctx)
    buildings = [b for b in ctx.of("building") if _mesh(b) is not None]
    if not buildings:
        raise Skip("the scene has no buildings")
    findings: list[dict[str, Any]] = []
    values, weights = [], []
    stats: dict[str, Any] = {}
    for building in buildings:
        vertices, triangles = _mesh(building)
        roles = np.asarray(getattr(building.params, "face_roles", None) or [1] * len(triangles))
        if len(roles) != len(triangles):
            continue
        walls = triangles[roles == 1]
        if len(walls) == 0:
            continue
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        xyz = _outdoor_points(cloud, lo[0] - FACADE_NEAR_M, hi[0] + FACADE_NEAR_M, lo[1] - FACADE_NEAR_M,
                              hi[1] + FACADE_NEAR_M, FACADE_CODES)
        if len(xyz) < 50:
            continue
        good_area, bad_area, distances = _facade_areas(vertices, walls, xyz)
        if good_area + bad_area <= 0:
            continue
        score = good_area / (good_area + bad_area) if bad_area else 1.0
        values.append(score)
        weights.append(good_area + bad_area)
        median = float(np.median(distances)) if distances else 0.0
        stats[building.id] = {"score": round(score, 3), "median_offset_m": round(median, 3)}
        if score < 0.85:
            findings.append({"ids": [building.id], "score": round(score, 3),
                             "text": f"{building.id}: {100 * (1 - score):.0f} % of the facade area lies off its wall points "
                                     f"(median {median * 100:.0f} cm)"})
    if not values:
        raise Skip("no facade with enough wall points")
    score = float(np.average(values, weights=weights))
    ids = [f["ids"][0] for f in findings]
    details = ("every facade lies on its wall points" if not findings else
               "; ".join(f["text"] for f in findings[:6]) + " -- move the facade planes onto the wall points")
    return result("outdoor.facade_fit", score, not findings, details, ids,
                  metrics={"buildings": len(values), "facades": stats, "findings": findings[:20]})


def check_roof_fit_strict(ctx: Any) -> Check:
    import shapely

    from samcloud.assistant.quality.outdoor_fit import ROOF_CODES, _grid_max, _mesh, _raster_roof, cloud_of

    cloud = cloud_of(ctx)
    buildings = [b for b in ctx.of("building") if _mesh(b) is not None]
    if not buildings:
        raise Skip("the scene has no buildings")
    findings: list[dict[str, Any]] = []
    values, weights = [], []
    stats: dict[str, Any] = {}
    parapets = scene_parapets(ctx)
    for building in buildings:
        vertices, triangles = _mesh(building)
        roles = np.asarray(getattr(building.params, "face_roles", None) or [2] * len(triangles))
        if len(roles) != len(triangles) or not np.any(roles == 2):
            continue
        footprint = ctx.building_footprints.get(building.id)
        if footprint is None or footprint.area < 4.0:
            continue
        x0, y0, x1, y1 = footprint.bounds
        origin = np.array([x0, y0])
        shape = (max(1, int(math.ceil((x1 - x0) / ROOF_CELL_M))), max(1, int(math.ceil((y1 - y0) / ROOF_CELL_M))))
        model = _raster_roof(vertices, triangles[roles == 2], origin, ROOF_CELL_M, shape)
        xyz = _outdoor_points(cloud, x0, x1, y0, y1, ROOF_CODES)
        measured = _grid_max(xyz[:, :2], xyz[:, 2], origin, ROOF_CELL_M, shape, q=90.0)
        ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
        cx, cy = origin[0] + (ii + 0.5) * ROOF_CELL_M, origin[1] + (jj + 0.5) * ROOF_CELL_M
        inside = shapely.contains_xy(footprint, cx, cy)  # eaves included
        zone = parapet_zone(parapets.get(str(building.id), ()))
        if zone is not None:  # The parapet top is no roof (a roof at the roof level beside a parapet is right)
            inside &= ~shapely.contains_xy(zone, cx, cy)
        both = inside & np.isfinite(model) & np.isfinite(measured)
        if both.sum() < 8:
            continue
        dz = np.clip(measured[both] - model[both], -3.0, 3.0)
        p90 = float(np.percentile(np.abs(dz), 90))
        rmse = float(np.sqrt(np.mean(dz ** 2)))
        score = _ramp(p90, ROOF_P90_GOOD_M, ROOF_P90_ZERO_M)
        values.append(score)
        weights.append(float(footprint.area))
        stats[building.id] = {"p90_m": round(p90, 3), "rmse_m": round(rmse, 3), "cells": int(both.sum()),
                              "bias_m": round(float(np.median(dz)), 3)}
        if p90 > ROOF_P90_GOOD_M or rmse > ROOF_RMSE_LIMIT_M:
            findings.append({"ids": [building.id], "p90_m": round(p90, 3), "rmse_m": round(rmse, 3),
                             "text": f"{building.id}: roof p90 {p90 * 100:.0f} cm / RMSE {rmse * 100:.0f} cm from its points "
                                     f"(limit {ROOF_P90_GOOD_M * 100:.0f} / {ROOF_RMSE_LIMIT_M * 100:.0f} cm incl. eaves)"})
    if not values:
        raise Skip("no roof with enough roof points")
    score = float(np.average(values, weights=weights))
    ids = [f["ids"][0] for f in findings]
    details = ("every roof lies within 12 cm (p90) of its points" if not findings else
               "; ".join(f["text"] for f in findings[:6]) + " -- fit roof faces and eaves to the roof points")
    return result("outdoor.roof_fit_strict", score, not findings, details, ids,
                  metrics={"buildings": len(values), "roofs": stats, "findings": findings[:20]})


def _curb_fit(cloud: Any, element: Any) -> tuple[float, str] | None:
    axis = np.asarray(getattr(element.params, "axis", None) or [], dtype=float)
    if len(axis) < 2:
        return None
    lo, hi = axis.min(axis=0) - 1.0, axis.max(axis=0) + 1.0
    xyz = _outdoor_points(cloud, lo[0], hi[0], lo[1], hi[1], (CURB_CODE,))
    if len(xyz) < 10:
        return 0.3, "no curb points along it"
    from shapely.geometry import LineString, Point

    line = LineString(axis[:, :2])
    sample = xyz[:: max(1, len(xyz) // 400)]
    distance = np.array([line.distance(Point(p[0], p[1])) for p in sample])
    near = distance[distance <= 1.0]
    if len(near) < 5:
        return 0.3, "its curb points lie more than 1 m away"
    median = float(np.median(near))
    return _ramp(median, 0.08, 0.40), f"median {median * 100:.0f} cm from its curb points"


def _manhole_fit(cloud: Any, element: Any) -> tuple[float, str] | None:
    centre = np.asarray(getattr(element.params, "center", None) or [], dtype=float)
    if len(centre) < 2:
        return None
    xyz = _outdoor_points(cloud, centre[0] - 1.5, centre[0] + 1.5, centre[1] - 1.5, centre[1] + 1.5, (MANHOLE_CODE,))
    if len(xyz) < 10:
        return 0.4, "no manhole points around it"
    offset = float(np.linalg.norm(np.median(xyz[:, :2], axis=0) - centre[:2]))
    return _ramp(offset, 0.10, 0.60), f"{offset * 100:.0f} cm from the centre of its manhole points"


def _tree_fit(cloud: Any, element: Any) -> tuple[float, str] | None:
    trunk = np.asarray(getattr(element.params, "trunk_xy", None) or [], dtype=float)
    if len(trunk) < 2:
        return None
    radius = max(1.5, float(getattr(element.params, "crown_diameter", 3.0) or 3.0) * 0.75)
    xyz = _outdoor_points(cloud, trunk[0] - radius, trunk[0] + radius, trunk[1] - radius, trunk[1] + radius, TREE_CODES)
    if len(xyz) < 20:
        return 0.3, "no tree points around it"
    offset = float(np.linalg.norm(np.median(xyz[:, :2], axis=0) - trunk[:2]))
    height = float(getattr(element.params, "height", 0.0) or 0.0)
    base = float(getattr(element.params, "base_z", 0.0) or 0.0)
    top = float(np.percentile(xyz[:, 2], 98))
    dh = (base + height) - top if height > 0 else 0.0
    score = 0.5 * _ramp(offset, 0.5, 2.0) + 0.5 * _ramp(dh, 0.75, 3.0)
    return score, f"crown centre {offset:.1f} m off, top {abs(dh):.1f} m {'above' if dh > 0 else 'below'} its points"


def check_object_point_fit(ctx: Any) -> Check:
    from samcloud.assistant.quality.outdoor_fit import cloud_of

    cloud = cloud_of(ctx)
    functions = {"curb": _curb_fit, "manhole": _manhole_fit, "tree": _tree_fit}
    findings: list[dict[str, Any]] = []
    values: list[float] = []
    per_kind: dict[str, list[float]] = {}
    for kind, function in functions.items():
        for element in ctx.of(kind):
            try:
                measured = function(cloud, element)
            except Exception:  # noqa: BLE001 - one broken element is not the check
                measured = None
            if measured is None:
                continue
            score, text = measured
            values.append(score)
            per_kind.setdefault(kind, []).append(score)
            if score < 0.7:
                findings.append({"ids": [element.id], "kind": kind, "score": round(score, 3),
                                 "text": f"{element.id} ({kind}): {text}"})
    if not values:
        raise Skip("no curbs, manholes or trees")
    findings.sort(key=lambda item: item["score"])
    score = float(np.mean(values))
    ids = [f["ids"][0] for f in findings]
    details = ("curbs, manholes and trees sit on their points" if not findings else
               "; ".join(f["text"] for f in findings[:6]) + " -- move them onto their points")
    return result("outdoor.object_point_fit", score, not findings, details, ids,
                  metrics={"objects": len(values), "per_kind": {k: round(float(np.mean(v)), 3) for k, v in per_kind.items()},
                           "findings": findings[:20], "listed": id_list(ids)})


INDOOR_FUNCTIONS = {
    "indoor.photo_depth": check_photo_depth,
    "indoor.photo_edges": check_photo_edges,
    "indoor.photo_silhouette": check_photo_silhouette,
    "indoor.seen_empty": check_indoor_seen_empty,
    "indoor.furniture_fit": check_furniture_fit,
    "indoor.opening_fit": check_opening_fit,
}
OUTDOOR_FUNCTIONS = {
    "outdoor.photo_depth": check_photo_depth,
    "outdoor.photo_edges": check_photo_edges,
    "outdoor.photo_silhouette": check_photo_silhouette,
    "outdoor.seen_empty": check_outdoor_seen_empty,
    "outdoor.facade_fit": check_facade_fit,
    "outdoor.roof_fit_strict": check_roof_fit_strict,
    "outdoor.object_point_fit": check_object_point_fit,
}

__all__ = ["INDOOR_FUNCTIONS", "OUTDOOR_FUNCTIONS", "furniture_measures", "photo_result"]
