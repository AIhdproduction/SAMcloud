# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Eaves / roof-edge height from the measured wall top (``buildings.eaves``).

The DSM roof planes decide the roof height at the roof outline.  Where a flat or gently sloped roof ends in a
parapet (Attika), a raised fascia or an upstand, the fitted plane lies below the measured wall top: the facade
stops 0.3-1 m too low and the fascia height does not match the photos.  For every facade edge of a building with
``buildings.facade_inset`` applied this module

1. measures the wall top: vertical facade points on the facade line (normal facing out), per 0.5 m bin along
   the edge the upper quantile of their height; the eave is the level most bins agree on;
2. compares it with the model roof at the facade line; only horizontal roof edges (eaves, not verges / gable
   ends) whose wall top lies clearly above the roof and whose DSM confirms a solid edge there are raised;
3. returns one band per raised edge (the overhang strip plus a ``parapet_width_m`` strip behind the facade line)
   with the measured top height; :func:`samcloud.buildings.overhang.extrude_overhang` raises the roof pieces in
   the band to it, so facade top, fascia and roof edge share the measured height;
4. where the wall ends clearly deeper under an overhang than the assumed slab thickness, the overhang soffit of
   that edge moves down to the measured wall top (deep fascia).

Everything is behind ``buildings.eaves.enabled``; edges without a clear measurement keep the plane height.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import numpy as np
import shapely
from shapely.geometry import Polygon

DEFAULT_EAVES: dict[str, object] = {
    "enabled": True,             # On (parapets as own elements, consistent per building); false: roof edge = fitted plane
    "parapet_mode": "element",   # element: measured parapets become own IfcWall PARAPET elements on the roof edge (the roof
                                 # mesh stays at the plane); raise: previous behaviour, the roof mesh is raised in the band
    "parapet_majority": 0.5,     # parapets on at least this share of the flat roof edge length: edges without evidence get one too
    "parapet_hysteresis": 0.5,   # ... and so do edges measured at least this share of min_raise_m above the roof
    "default_parapet_width_m": 0.25,  # parapet thickness where the DSM gives none
    "corner_snap_m": 1.0,        # parapet ends this close to a facade corner run to the corner
    "line_tolerance_m": 0.12,    # facade points this close to the facade line (either side) carry the wall top
    "normal_tolerance_deg": 25.0,  # their normals face out within this angle
    "max_normal_z": 0.3,         # |normal z| below this (vertical wall points)
    "corner_margin_m": 0.3,      # points this close to the edge ends belong to the neighbouring facade
    "min_edge_m": 2.0,           # shorter facade edges keep the plane height
    "bin_m": 0.5,                # wall-top bins along the edge
    "min_bin_points": 8,         # a bin needs this many facade points
    "top_rank": 5,               # wall top of a bin: its highest point with 4 more within 15 cm below (single outliers ignored)
    "min_bin_share": 0.4,        # share of the edge bins that must carry facade points
    "flat_tolerance_m": 0.15,    # bin tops within this of the eave level form the eave line ...
    "min_flat_share": 0.5,       # ... which must hold this share of the measured bins (a straight horizontal top)
    "max_roof_range_m": 0.3,     # the model roof along the edge varies at most this much (eave, not verge / gable end)
    "min_raise_m": 0.15,         # smaller differences keep the plane height
    "max_raise_m": 1.5,          # larger differences are another storey / an attached wall, not the roof edge
    "max_fascia_m": 0.8,         # a wall top this far below the roof edge at most lowers the overhang soffit (deep fascia)
    "parapet_width_m": 0.6,      # the raised band reaches at most this far behind the facade line ...
    "min_parapet_width_m": 0.1,  # ... as far as the DSM stays within flat_tolerance_m of the wall top, at least this far
    "dsm_support_m": 0.25,       # the DSM over the band must reach the raised top within this
}


def eaves_settings(value: Mapping[str, object] | None) -> dict[str, object]:
    """``buildings.eaves`` completed with defaults."""
    result = dict(DEFAULT_EAVES)
    for key, item in (value or {}).items():
        if key in result:
            if key == "enabled":
                result[key] = bool(item)
            elif key == "parapet_mode":
                result[key] = str(item)
            elif key in ("min_bin_points", "top_rank"):
                result[key] = int(item)
            else:
                result[key] = float(item)
    return result


def _sample_ground(ground_fn: Callable | None, xy: np.ndarray) -> np.ndarray:
    from samcloud.buildings.overhang import _sample_ground as sample

    return sample(ground_fn, xy)


def _dsm_fallback(report: dict, dsm: np.ndarray, inner: np.ndarray, ring: np.ndarray, index: int, model_z: float,
                  cfg: Mapping[str, object], bands: list) -> None:
    """An edge without usable facade points is decided on the DSM alone (drone data always has it): the DSM in a strip
    up to ``parapet_width_m`` behind the facade line clearly above the model roof = parapet (status ``raised``, evidence
    ``dsm``); level with it = counter-evidence (``DSM does not confirm the edge``)."""
    if not len(dsm):
        return
    count = len(inner)
    start, end = inner[index], inner[(index + 1) % count]
    vector = end - start
    length = float(np.linalg.norm(vector))
    if length < float(cfg["min_edge_m"]):
        return
    direction = vector / length
    outward = np.array((direction[1], -direction[0]))
    margin = float(cfg["corner_margin_m"])
    relative = dsm[:, :2] - start
    along, depth = relative @ direction, -(relative @ outward)
    strip = (along >= margin) & (along <= length - margin)
    # Reaching out to the roof outline (overhang strip) invented a parapet from a neighbouring wall on a drone test project
    # building-7; the band stays at the facade line
    reach_out = 0.05
    edge = strip & (depth >= -reach_out) & (depth <= 0.35)
    inside = strip & (depth >= 1.0) & (depth <= 2.0)
    if edge.sum() < 8 or inside.sum() < 8:
        return
    # The highest 0.1 m band across the edge (its 80th percentile along the edge, so a parapet on part of the edge
    # counts): a narrow parapet is a minority of a wide band's cells, the whole band's percentile missed it
    tops = [float(np.percentile(dsm[edge & (depth >= lower) & (depth < lower + 0.1), 2], 80))
            for lower in np.arange(-reach_out, 0.35, 0.1) if (edge & (depth >= lower) & (depth < lower + 0.1)).sum() >= 8]
    edge_top = max(tops) if tops else float(np.percentile(dsm[edge, 2], 80))
    inner_level = float(np.median(dsm[inside, 2]))
    raise_m = edge_top - max(model_z, inner_level)
    report.update({"dsm_edge_z": round(edge_top, 3), "dsm_inner_z": round(inner_level, 3), "raise_m": round(raise_m, 3), "evidence": "dsm"})
    if float(cfg["min_raise_m"]) <= raise_m <= float(cfg["max_raise_m"]):
        depth_m = float(cfg["min_parapet_width_m"])
        for lower in np.arange(0.0, float(cfg["parapet_width_m"]) - 1e-9, 0.1):
            in_bin = strip & (depth >= lower) & (depth < lower + 0.1)
            if in_bin.sum() < 2 or float(np.median(dsm[in_bin, 2])) < edge_top - float(cfg["flat_tolerance_m"]):
                break
            depth_m = max(depth_m, float(lower) + 0.1)
        report.update({"status": "raised", "wall_top_z": round(edge_top, 3), "parapet_width_m": round(depth_m, 2)})
    elif raise_m < 0.5 * float(cfg["min_raise_m"]) and abs(inner_level - model_z) <= float(cfg["flat_tolerance_m"]):
        report["status"] = "DSM does not confirm the edge"


def measure_eaves(
    ring: np.ndarray,
    inner: np.ndarray,
    xyz: np.ndarray,
    normals: np.ndarray | None,
    classes: np.ndarray | None,
    *,
    roof_fn: Callable[[np.ndarray], np.ndarray],
    ground_fn: Callable | None,
    dsm_xyz: np.ndarray | None,
    settings: Mapping[str, object],
    soffit_thickness_m: float = 0.2,
    codes: tuple[int, ...] = (6, 103, 104, 144, 145),
) -> tuple[list[tuple[Polygon, float | None, float | None]], list[dict]]:
    """Eave bands ``[(polygon, top_z, soffit_z)]`` and one report per edge of the CCW roof outline ``ring`` / facade ``inner``.

    ``top_z`` raises the roof edge (parapet / upstand above the fitted plane: overhang strip plus ``parapet_width_m``
    behind the facade line); ``soffit_z`` lowers the overhang underside of an edge whose wall ends clearly deeper below
    the roof than ``soffit_thickness_m`` (deep fascia, at most ``max_fascia_m``).

    ``ring`` and ``inner`` have the same vertex count (edge ``i`` of the facade polygon is edge ``i`` of the roof
    outline shifted by the measured facade offset).  ``roof_fn(xy)`` is the model roof height (fitted planes).
    The outer face of a parapet is often labelled roof: vertical roof-class points (default codes building, door,
    window, inclined / flat roof) count as wall when their normal faces out of the facade.
    """
    cfg = eaves_settings(settings)
    ring = np.asarray(ring, dtype=float)
    inner = np.asarray(inner, dtype=float)
    count = len(ring)
    reports: list[dict] = [{"edge": index, "status": "not measured"} for index in range(count)]
    bands: list[tuple[Polygon, float]] = []
    xyz = np.asarray(xyz, dtype=float)
    if normals is None or len(normals) != len(xyz) or count < 3 or len(inner) != count:
        return bands, reports
    normals = np.asarray(normals, dtype=float)
    keep = np.abs(normals[:, 2]) < float(cfg["max_normal_z"])
    if classes is not None and len(classes) == len(xyz):
        keep &= np.isin(np.asarray(classes), codes)
    tol = float(cfg["line_tolerance_m"])
    facade = Polygon(inner)
    band_area = facade.buffer(tol + 0.05, join_style=2)
    keep &= shapely.contains_xy(band_area, xyz[:, 0], xyz[:, 1])
    core = facade.buffer(-(tol + 0.05), join_style=2)
    if not core.is_empty:
        keep[keep] = ~shapely.contains_xy(core, xyz[keep, 0], xyz[keep, 1])
    points, point_normals = xyz[keep], normals[keep]
    if len(points):
        above = points[:, 2] >= _sample_ground(ground_fn, points[:, :2]) + 0.5
        points, point_normals = points[above], point_normals[above]
    nxy = point_normals[:, :2]
    nlen = np.linalg.norm(nxy, axis=1)
    nxy = nxy / np.where(nlen > 1e-9, nlen, 1.0)[:, None]
    cos_tol = math.cos(math.radians(float(cfg["normal_tolerance_deg"])))
    dsm = np.asarray(dsm_xyz, dtype=float) if dsm_xyz is not None and len(dsm_xyz) else np.empty((0, 3))
    margin = float(cfg["corner_margin_m"])
    bin_m = float(cfg["bin_m"])
    width = float(cfg["parapet_width_m"])
    for index in range(count):
        report = reports[index]
        start, end = inner[index], inner[(index + 1) % count]
        vector = end - start
        length = float(np.linalg.norm(vector))
        report["length_m"] = round(length, 3)
        if length < float(cfg["min_edge_m"]):
            report["status"] = "short edge"
            continue
        direction = vector / length
        outward = np.array((direction[1], -direction[0]))
        # model roof along the facade line (just inside it)
        samples = np.arange(margin, length - margin + 1e-9, 0.25)
        if len(samples) < 2:
            report["status"] = "short edge"
            continue
        probe = start + np.outer(samples, direction) - 0.05 * outward
        roof_z = np.asarray(roof_fn(probe), dtype=float)
        roof_z = roof_z[np.isfinite(roof_z)]
        if not len(roof_z):
            report["status"] = "no roof"
            continue
        model_z = float(np.median(roof_z))
        roof_range = float(np.percentile(roof_z, 95) - np.percentile(roof_z, 5))
        report.update({"model_z": round(model_z, 3), "roof_range_m": round(roof_range, 3)})
        if roof_range > float(cfg["max_roof_range_m"]):
            report["status"] = "sloped roof edge"
            continue
        if not len(points):
            report["status"] = "no facade points"
            _dsm_fallback(report, dsm, inner, ring, index, model_z, cfg, bands)
            continue
        relative = points[:, :2] - start
        along = relative @ direction
        across = relative @ outward
        chosen = (along >= margin) & (along <= length - margin) & (np.abs(across) <= tol) & ((nxy @ outward) >= cos_tol)
        chosen &= points[:, 2] <= model_z + float(cfg["max_raise_m"]) + 0.3
        if chosen.sum() < int(cfg["min_bin_points"]):
            report["status"] = "no facade points"
            _dsm_fallback(report, dsm, inner, ring, index, model_z, cfg, bands)
            continue
        t = along[chosen]
        z = points[chosen, 2]
        bins = max(1, int(math.ceil((length - 2 * margin) / bin_m)))
        slot = np.clip(((t - margin) / bin_m).astype(int), 0, bins - 1)
        tops = []
        for value in np.unique(slot):
            in_bin = z[slot == value]
            if len(in_bin) >= int(cfg["min_bin_points"]):
                ordered = np.sort(in_bin)[::-1]
                rank = min(int(cfg["top_rank"]), len(ordered))
                # the highest point with rank-1 further points within 15 cm below it (single outliers above are skipped)
                spans = ordered[: len(ordered) - rank + 1] - ordered[rank - 1:]
                dense = np.flatnonzero(spans <= 0.15)
                tops.append(float(ordered[dense[0]]) if len(dense) else float(ordered[rank - 1]))
        tops_array = np.asarray(tops, dtype=float)
        share = len(tops_array) / bins
        report.update({"bins": int(len(tops_array)), "bin_share": round(share, 3)})
        if len(tops_array) < 3 or share < float(cfg["min_bin_share"]):
            report["status"] = "few wall-top bins"
            _dsm_fallback(report, dsm, inner, ring, index, model_z, cfg, bands)
            continue
        level = float(np.percentile(tops_array, 70))
        flat = np.abs(tops_array - level) <= float(cfg["flat_tolerance_m"])
        flat_share = float(flat.mean())
        if flat.any():
            level = float(np.median(tops_array[flat]))
            flat = np.abs(tops_array - level) <= float(cfg["flat_tolerance_m"])
            flat_share = float(flat.mean())
        raise_m = level - model_z
        report.update({"wall_top_z": round(level, 3), "flat_share": round(flat_share, 3), "raise_m": round(raise_m, 3)})
        if flat_share < float(cfg["min_flat_share"]):
            report["status"] = "uneven wall top"
            _dsm_fallback(report, dsm, inner, ring, index, model_z, cfg, bands)
            continue
        outer_start, outer_end = ring[index], ring[(index + 1) % count]
        quad = Polygon([outer_start, outer_end, end, start])
        if not quad.is_valid:  # bow tie: the facade line crosses the roof outline edge (one end in front, one behind)
            quad = shapely.make_valid(quad)
        parts = [part for part in getattr(quad, "geoms", [quad]) if isinstance(part, Polygon) and part.area > 1e-6]
        strip = shapely.union_all(parts) if parts else Polygon()
        overhang = strip.difference(facade) if not strip.is_empty else strip
        has_strip = float(overhang.area) >= 0.02 * length  # a real overhang outside the facade line (mean depth >= 2 cm)
        if raise_m < float(cfg["min_raise_m"]):
            drop = -raise_m
            if has_strip and soffit_thickness_m + float(cfg["min_raise_m"]) <= drop <= float(cfg["max_fascia_m"]):
                # the wall ends under a deeper roof edge than the assumed slab: fascia / soffit down to the wall top
                report["status"] = "deep fascia"
                bands.append((overhang, None, level))
            else:
                report["status"] = "roof edge fits" if drop < soffit_thickness_m + float(cfg["min_raise_m"]) else "wall top below the roof edge"
            continue
        if raise_m > float(cfg["max_raise_m"]):
            report["status"] = "wall top far above the roof edge"
            continue
        if not len(dsm):
            report["status"] = "no DSM"
            continue
        # DSM profile across the edge (0.1 m bins, inward positive from the facade line): the raised band reaches as far
        # behind the facade as the DSM stays at the wall top (measured parapet / upstand width)
        relative_dsm = dsm[:, :2] - start
        dsm_along, dsm_in = relative_dsm @ direction, -(relative_dsm @ outward)
        reach_out = max(0.0, float((outer_start - start) @ outward), float((outer_end - end) @ outward)) + 0.05
        near = (dsm_along >= margin) & (dsm_along <= length - margin) & (dsm_in >= -reach_out) & (dsm_in <= width + 0.1)
        if near.sum() < 3:
            report["status"] = "no DSM over the edge"
            continue
        dsm_z, dsm_d = dsm[near, 2], dsm_in[near]
        edge_cells = dsm_d < 0.1  # overhang strip and the first 10 cm behind the facade line
        dsm_top = float(np.percentile(dsm_z[edge_cells], 90)) if edge_cells.sum() >= 3 else float("nan")
        report["dsm_top_z"] = round(dsm_top, 3) if math.isfinite(dsm_top) else None
        if not math.isfinite(dsm_top) or dsm_top < level - float(cfg["dsm_support_m"]):
            report["status"] = "DSM does not confirm the edge"
            continue
        depth_m = float(cfg["min_parapet_width_m"])
        for lower in np.arange(0.0, width - 1e-9, 0.1):
            in_bin = (dsm_d >= lower) & (dsm_d < lower + 0.1)
            if in_bin.sum() < 2 or float(np.median(dsm_z[in_bin])) < level - float(cfg["flat_tolerance_m"]):
                break
            depth_m = max(depth_m, float(lower) + 0.1)
        report["parapet_width_m"] = round(depth_m, 2)
        back = -outward * depth_m
        band = shapely.union_all([Polygon([start, end, end + back, start + back]), strip])
        report["status"] = "raised"
        bands.append((band, level, None))
    return bands, reports


# edge statuses of :func:`measure_eaves` that are evidence AGAINST a parapet on the edge (the wall top or the DSM was
# measured at the roof level, the edge is sloped, or the wall continues as another storey)
COUNTER_EVIDENCE = ("roof edge fits", "deep fascia", "wall top below the roof edge", "DSM does not confirm the edge",
                    "sloped roof edge", "wall top far above the roof edge")


def harmonize_parapets(ring: np.ndarray, inner: np.ndarray, reports: list[dict], settings: Mapping[str, object]) -> tuple[list[dict], dict]:
    """Per-edge parapet decision with hysteresis and a building-wide consistency rule.

    * measured parapet (status ``raised``): parapet with the measured top and width;
    * counter-evidence (:data:`COUNTER_EVIDENCE`): no parapet - except a measured raise of at least
      ``parapet_hysteresis`` x ``min_raise_m`` when the building has parapets on the majority of its edges;
    * no evidence (no facade points, too few bins, uneven top, no DSM ...): a parapet when parapets run along at least
      ``parapet_majority`` of the flat edge length (height = median measured raise, width = median measured width or
      ``default_parapet_width_m``), otherwise none; short edges between two parapet edges continue the parapet.

    Returns ``(parapets, report)``; every parapet is ``{"edge", "start", "end" (facade line), "roof_z", "top_z",
    "width", "evidence": "measured" | "assumed"}``.
    """
    cfg = eaves_settings(settings)
    count = len(reports)
    inner = np.asarray(inner, dtype=float)
    lengths = [float(np.linalg.norm(inner[(i + 1) % count] - inner[i])) for i in range(count)] if count else []
    min_raise = float(cfg["min_raise_m"])
    measured = [i for i, row in enumerate(reports) if row.get("status") == "raised"]
    flat = [i for i, row in enumerate(reports) if row.get("status") not in ("sloped roof edge", "no roof")
            and lengths[i] >= float(cfg["min_edge_m"])]
    flat_length = sum(lengths[i] for i in flat)
    measured_length = sum(lengths[i] for i in measured if i in flat)
    counter_length = sum(lengths[i] for i in flat if reports[i].get("status") in COUNTER_EVIDENCE)
    evidenced = measured_length + counter_length
    # majority among the edges with evidence (parapet measured vs. flush measured), and the parapets must not be a
    # single short stretch (at least 20 % of the flat edge length)
    share = measured_length / evidenced if evidenced > 1e-9 else 0.0
    majority = bool(measured) and share >= float(cfg["parapet_majority"]) and measured_length >= 0.2 * flat_length
    raises = [float(reports[i]["raise_m"]) for i in measured if reports[i].get("raise_m") is not None]
    widths = [float(reports[i]["parapet_width_m"]) for i in measured if reports[i].get("parapet_width_m") is not None]
    raise_default = float(np.median(raises)) if raises else None
    width_default = float(np.median(widths)) if widths else float(cfg["default_parapet_width_m"])
    decision: dict[int, dict] = {}
    for i, row in enumerate(reports):
        status = row.get("status")
        roof_z = row.get("model_z")
        if status == "raised":
            decision[i] = {"top_z": float(row["wall_top_z"]), "width": float(row.get("parapet_width_m") or width_default),
                           "evidence": "measured", "roof_z": roof_z}
        elif not majority or roof_z is None or raise_default is None:
            continue
        elif status in COUNTER_EVIDENCE:
            weak = row.get("raise_m")
            if status == "roof edge fits" and weak is not None and float(weak) >= float(cfg["parapet_hysteresis"]) * min_raise:
                decision[i] = {"top_z": float(row.get("wall_top_z", float(roof_z) + float(weak))), "width": width_default,
                               "evidence": "measured", "roof_z": roof_z}
        elif status != "short edge":
            decision[i] = {"top_z": float(roof_z) + raise_default, "width": width_default, "evidence": "assumed", "roof_z": roof_z}
    if majority:  # short jogs between two parapet edges continue the parapet
        for i, row in enumerate(reports):
            if i in decision or row.get("status") != "short edge":
                continue
            before, after = decision.get((i - 1) % count), decision.get((i + 1) % count)
            if before and after and before.get("roof_z") is not None and after.get("roof_z") is not None:
                decision[i] = {"top_z": float(np.mean([before["top_z"], after["top_z"]])), "width": width_default,
                               "evidence": "assumed", "roof_z": float(np.mean([float(before["roof_z"]), float(after["roof_z"])]))}
    parapets = []
    for i in sorted(decision):
        item = decision[i]
        if item.get("roof_z") is None or float(item["top_z"]) - float(item["roof_z"]) <= 0.05:
            continue
        parapets.append({"edge": int(i), "start": inner[i].round(4).tolist(), "end": inner[(i + 1) % count].round(4).tolist(),
                         "roof_z": round(float(item["roof_z"]), 3), "top_z": round(float(item["top_z"]), 3),
                         "width": round(max(float(item["width"]), float(cfg["min_parapet_width_m"])), 3), "evidence": item["evidence"]})
    report = {"edges": count, "measured": len(measured), "flat_length_m": round(flat_length, 2), "measured_share": round(share, 3),
              "majority": majority, "parapets": len(parapets), "assumed": sum(p["evidence"] == "assumed" for p in parapets),
              "counter_evidence": sum(reports[i].get("status") in COUNTER_EVIDENCE for i in range(count)),
              "counter_segments": [[inner[i].round(3).tolist(), inner[(i + 1) % count].round(3).tolist()]
                                   for i in range(count) if reports[i].get("status") in COUNTER_EVIDENCE and i not in decision]}
    return parapets, report


def snap_parapets(parapets: list[dict], facade: Polygon, settings: Mapping[str, object]) -> list[dict]:
    """Move every parapet onto the facade polygon actually built (after outline cleaning): the best aligned facade edge
    (parallel within 10 degrees, within 0.6 m), clipped to the parapet's extent and run to the corners within
    ``corner_snap_m``.  Parapets without a matching edge are dropped; open rim ends are closed
    (:func:`close_parapet_gaps`)."""
    cfg = eaves_settings(settings)
    ring = np.asarray(facade.exterior.coords, dtype=float)[:-1, :2]
    if len(ring) >= 3 and not Polygon(ring).exterior.is_ccw:
        ring = ring[::-1]
    count = len(ring)
    out = []
    snap = float(cfg["corner_snap_m"])
    for item in parapets:
        a, b = np.asarray(item["start"], dtype=float), np.asarray(item["end"], dtype=float)
        direction = b - a
        length = float(np.linalg.norm(direction))
        if length < 1e-6:
            continue
        direction /= length
        best = None
        for i in range(count):
            p, q = ring[i], ring[(i + 1) % count]
            edge = q - p
            edge_length = float(np.linalg.norm(edge))
            if edge_length < 1e-6:
                continue
            unit = edge / edge_length
            if float(unit @ direction) < math.cos(math.radians(10.0)):
                continue
            normal = np.array((-unit[1], unit[0]))
            distance = max(abs(float((a - p) @ normal)), abs(float((b - p) @ normal)))
            lo, hi = sorted((float((a - p) @ unit), float((b - p) @ unit)))
            overlap = min(hi, edge_length) - max(lo, 0.0)
            if distance > 0.6 or overlap <= 0.1:
                continue
            if best is None or overlap > best[0]:
                best = (overlap, i, p, unit, edge_length)
        if best is None:
            continue
        _overlap, i, p, unit, edge_length = best
        t0, t1 = sorted((float((a - p) @ unit), float((b - p) @ unit)))
        t0 = 0.0 if t0 <= snap else max(t0, 0.0)
        t1 = edge_length if t1 >= edge_length - snap else min(t1, edge_length)
        if t1 - t0 < 0.3:
            continue
        out.append({**item, "facade_edge": int(i), "start": (p + unit * t0).round(4).tolist(), "end": (p + unit * t1).round(4).tolist()})
    return close_parapet_gaps(out, ring)


def close_parapet_gaps(parapets: list[dict], ring: np.ndarray, min_cover: float = 0.5) -> list[dict]:
    """The roof rim runs on round: a facade edge whose parapets cover at least ``min_cover`` of it gets its open
    end(s) closed up to a corner where the neighbouring facade edge also carries a parapet (the rim turns that corner),
    and gaps between two parapets of the same edge are closed; a parapet ending where the facade runs on straight (the next
    outline edge within 10 degrees, without a parapet) continues over it.  Extended parapets keep their top / width and
    are marked ``"continued": true``.  Edges without parapets or below ``min_cover`` stay as measured (counter evidence)."""
    count = len(ring)
    if count < 3 or not parapets:
        return parapets
    out = [dict(item) for item in parapets]
    by_edge: dict[int, list[dict]] = {}
    for item in out:
        by_edge.setdefault(int(item["facade_edge"]), []).append(item)
    for i, items in by_edge.items():
        p, q = ring[i], ring[(i + 1) % count]
        length = float(np.linalg.norm(q - p))
        if length < 1e-6:
            continue
        unit = (q - p) / length

        def span(item: dict) -> tuple[float, float]:
            return tuple(sorted((float((np.asarray(item["start"], float) - p) @ unit), float((np.asarray(item["end"], float) - p) @ unit))))

        items.sort(key=lambda item: span(item)[0])
        covered = sum(span(item)[1] - span(item)[0] for item in items)
        if covered < min_cover * length:
            continue
        spans = [list(span(item)) for item in items]
        if spans[0][0] > 1e-3 and (i - 1) % count in by_edge:
            spans[0][0] = 0.0
        if spans[-1][1] < length - 1e-3 and (i + 1) % count in by_edge:
            spans[-1][1] = length
        for k in range(len(spans) - 1):  # gaps between two parapets of one edge
            if spans[k + 1][0] > spans[k][1]:
                spans[k][1] = spans[k + 1][0]
        for item, (t0, t1) in zip(items, spans):
            if (t0, t1) != span(item):
                item.update({"start": (p + unit * t0).round(4).tolist(), "end": (p + unit * t1).round(4).tolist(), "continued": True})
    # a straight facade split into several outline edges: the rim runs on over the collinear edges without a parapet
    cos_limit = math.cos(math.radians(10.0))

    def unit_of(k: int) -> np.ndarray | None:
        edge = ring[(k + 1) % count] - ring[k]
        length = float(np.linalg.norm(edge))
        return edge / length if length > 1e-6 else None

    def reaches(item: dict, point: np.ndarray) -> bool:
        return min(float(np.linalg.norm(np.asarray(item["start"], float) - point)), float(np.linalg.norm(np.asarray(item["end"], float) - point))) <= 0.05

    for i in list(by_edge):
        for step in (1, -1):
            source = by_edge[i][-1 if step == 1 else 0]
            k, end_vertex = i, (i + 1) % count if step == 1 else i
            while reaches(source, ring[end_vertex]):
                k = (k + step) % count
                if k in by_edge or k == i or unit_of(k) is None or unit_of((k - step) % count) is None or float(unit_of(k) @ unit_of((k - step) % count)) < cos_limit:
                    break
                added = {**source, "facade_edge": int(k), "start": ring[k].round(4).tolist(), "end": ring[(k + 1) % count].round(4).tolist(), "continued": True}
                out.append(added)
                by_edge[k] = [added]
                source, end_vertex = added, (k + 1) % count if step == 1 else k
    return out


__all__ = ["COUNTER_EVIDENCE", "DEFAULT_EAVES", "close_parapet_gaps", "eaves_settings", "harmonize_parapets", "measure_eaves", "snap_parapets"]

