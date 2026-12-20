# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Closed roofs across split building instances (``buildings.roof_closure``).

The semantic instance step sometimes splits one building into two instances along an arbitrary line (a large flat
roof, an L-shaped block).  Each instance then derives its own facade outline from its own points only, and the strip
between the two outlines belongs to neither: the roof shows a hole down to the ground, the AI review later "repairs" it
with grey proxy boxes.

:func:`merge_split_instances` joins two instances when

* their footprints touch or overlap (gap <= ``max_gap_m``), and
* the DSM in a band across their common boundary is roof-high (at least ``min_roof_height_m`` above the terrain on
  ``min_roof_share`` of the cells), and
* one surface without a height step runs across the boundary: at samples along the common boundary the DSM on both
  sides agrees within ``max_step_m`` on at least ``min_continuous_share`` of them (a parapet, a step between row houses or
  a gable against a flat roof breaks it; superstructures elsewhere on the roofs do not matter).

The merged instance keeps the smallest building id, the union of the points, facades and roof planes and the closed
union of the footprints.  Generic: no project-specific shapes or numbers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

DEFAULT_ROOF_CLOSURE: dict[str, object] = {
    "enabled": True,
    "merge_instances": True,   # join instances that split one continuous roof
    "max_gap_m": 1.0,          # footprints at most this far apart
    "band_m": 1.5,             # DSM band on both sides of the common boundary
    "min_band_cells": 30,      # fewer DSM cells in the band: no decision (kept apart)
    "min_roof_height_m": 1.5,  # roof-high cells: at least this above the terrain ...
    "min_roof_share": 0.8,     # ... on this share of the band cells
    "max_step_m": 0.35,        # DSM height difference across the boundary that still counts as one roof surface ...
    "min_continuous_share": 0.6,  # ... at this share of the samples along the common boundary
    "absorb_roofless": True,   # partition: roofless regions not lower than the roof around them stay roof
    "extend_to_roof": True,    # the outline joins measured roof parts without facade points (walls assumed below)
    "extend_min_width_m": 1.5, # ... at least this wide (an eaves overhang band is not)
    "extend_min_area_m2": 4.0, # ... and this large
}


def roof_closure_settings(value: Mapping[str, object] | None) -> dict[str, object]:
    """``buildings.roof_closure`` completed with the defaults."""
    result = dict(DEFAULT_ROOF_CLOSURE)
    for key, item in (value or {}).items():
        if key not in result:
            continue
        if isinstance(DEFAULT_ROOF_CLOSURE[key], bool):
            result[key] = bool(item)
        elif key == "min_band_cells":
            result[key] = int(item)
        else:
            result[key] = float(item)
    return result


def _ground(sampler: Callable | None, xy: np.ndarray) -> np.ndarray:
    if sampler is None or not len(xy):
        return np.full(len(xy), np.nan)
    try:
        values = np.asarray(sampler(xy), dtype=float).reshape(-1)
    except Exception:  # noqa: BLE001 - scalar samplers
        values = np.asarray([float(sampler(float(x), float(y))) for x, y in xy], dtype=float)
    return values


def continuous_roof(first: Polygon, second: Polygon, dsm_xyz: np.ndarray, ground_sampler: Callable | None,
                    settings: Mapping[str, object] | None = None) -> dict:
    """Decide whether one continuous roof runs across the boundary of two footprints: ``{"merge": bool, ...}``."""
    cfg = roof_closure_settings(settings)
    info: dict = {"merge": False}
    if first is None or second is None or first.is_empty or second.is_empty:
        info["reason"] = "no footprint"
        return info
    gap = float(first.distance(second))
    info["gap_m"] = round(gap, 3)
    if gap > float(cfg["max_gap_m"]):
        info["reason"] = "apart"
        return info
    band_m = float(cfg["band_m"]) + gap / 2.0
    band = first.buffer(band_m).intersection(second.buffer(band_m))
    if band.is_empty or band.area <= 1e-6:
        info["reason"] = "no common boundary"
        return info
    xyz = np.asarray(dsm_xyz, dtype=float)
    if not len(xyz):
        info["reason"] = "no DSM"
        return info
    x0, y0, x1, y1 = band.bounds
    box = (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1)
    cells = xyz[box]
    if len(cells):
        cells = cells[shapely.contains_xy(band, cells[:, 0], cells[:, 1])]
    info["band_cells"] = int(len(cells))
    if len(cells) < int(cfg["min_band_cells"]):
        info["reason"] = "too few DSM cells across the boundary"
        return info
    above = cells[:, 2] - _ground(ground_sampler, cells[:, :2])
    roof_share = float(np.mean(np.nan_to_num(above, nan=np.inf) >= float(cfg["min_roof_height_m"])))
    info["roof_share"] = round(roof_share, 3)
    if roof_share < float(cfg["min_roof_share"]):
        info["reason"] = "the band is not roof-high"
        return info
    # the roof must continue ACROSS the common boundary: at samples along it, the DSM just inside one footprint and just
    # inside the other (discs of probe_m) agree within max_step_m; superstructures elsewhere on the roofs do not matter
    from scipy.spatial import cKDTree

    if gap > 0.05:
        # a measured ground strip between the footprints (a narrow alley) separates two buildings, however level
        alley = first.buffer(gap / 2.0 + 0.1).intersection(second.buffer(gap / 2.0 + 0.1)).difference(first).difference(second)
        if not alley.is_empty and alley.area > 0:
            in_alley = shapely.contains_xy(alley, cells[:, 0], cells[:, 1])
            low = in_alley & (np.nan_to_num(above, nan=np.inf) < float(cfg["min_roof_height_m"]))
            info["alley_ground_cells"] = int(low.sum())
            if low.sum() >= max(3, 0.3 * in_alley.sum()):
                info["reason"] = "measured ground between the buildings"
                return info
    roof = cells[np.nan_to_num(above, nan=np.inf) >= float(cfg["min_roof_height_m"])]
    shared = first.boundary.intersection(second.buffer(gap + 0.3))
    if shared.is_empty or shared.length < 1.0:
        shared = first.buffer(gap / 2.0 + 0.05).boundary.intersection(second.buffer(gap / 2.0 + 0.3))
    if shared.is_empty or shared.length < 1.0:
        info["reason"] = "no common boundary"
        return info
    tree = cKDTree(roof[:, :2])
    steps, measured = [], 0
    for distance in np.arange(0.25, shared.length, 0.5):
        point = np.asarray(shared.interpolate(distance).coords[0], dtype=float)[:2]
        near = roof[tree.query_ball_point(point, 1.5)]
        if len(near) < 6:
            continue
        in_first = shapely.contains_xy(first, near[:, 0], near[:, 1]) & ~shapely.contains_xy(second, near[:, 0], near[:, 1])
        in_second = shapely.contains_xy(second, near[:, 0], near[:, 1]) & ~shapely.contains_xy(first, near[:, 0], near[:, 1])
        if in_first.sum() < 3 or in_second.sum() < 3:
            # overlapping footprints: compare the two halves of the disc across the boundary line instead
            tangent = np.asarray(shared.interpolate(min(distance + 0.1, shared.length)).coords[0])[:2] - np.asarray(shared.interpolate(max(distance - 0.1, 0.0)).coords[0])[:2]
            if float(np.linalg.norm(tangent)) < 1e-9:
                continue
            normal = np.array((-tangent[1], tangent[0])) / float(np.linalg.norm(tangent))
            side = (near[:, :2] - point) @ normal
            in_first, in_second = side > 0.1, side < -0.1
            if in_first.sum() < 3 or in_second.sum() < 3:
                continue
        measured += 1
        steps.append(abs(float(np.median(near[in_first, 2])) - float(np.median(near[in_second, 2]))))
    info["boundary_samples"] = measured
    if measured < 3:
        info["reason"] = "too few DSM samples across the boundary"
        return info
    steps_array = np.asarray(steps)
    continuous = float(np.mean(steps_array <= float(cfg["max_step_m"])))
    info["continuous_share"] = round(continuous, 3)
    info["median_step_m"] = round(float(np.median(steps_array)), 3)
    if continuous < float(cfg["min_continuous_share"]):
        info["reason"] = "height step between the roofs"
        return info
    info.update(merge=True, reason="one continuous roof across the boundary")
    return info


def _closed_union(polygons: list[Polygon], gap: float) -> Polygon | None:
    union = unary_union([p for p in polygons if p is not None and not p.is_empty])
    if union.is_empty:
        return None
    if union.geom_type != "Polygon":
        radius = max(0.25, gap / 2.0 + 0.05)
        union = union.buffer(radius, join_style=2).buffer(-radius, join_style=2)
    parts = [p for p in getattr(union, "geoms", [union]) if isinstance(p, Polygon) and not p.is_empty]
    if not parts:
        return None
    return Polygon(max(parts, key=lambda p: p.area).exterior)


def merge_split_instances(instances: list, dsm_xyz: np.ndarray, ground_sampler: Callable | None,
                          settings: Mapping[str, object] | None = None) -> tuple[list, list[dict]]:
    """Join building instances that split one continuous roof; returns (instances, merge report rows)."""
    cfg = roof_closure_settings(settings)
    items = list(instances or [])
    if not cfg["enabled"] or not cfg["merge_instances"] or len(items) < 2:
        return items, []
    report: list[dict] = []
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                fa, fb = getattr(a, "footprint", None), getattr(b, "footprint", None)
                if not isinstance(fa, Polygon) or not isinstance(fb, Polygon):
                    continue
                if str(getattr(a, "status", "ok")) not in ("ok", "warning") or str(getattr(b, "status", "ok")) not in ("ok", "warning"):
                    continue
                decision = continuous_roof(fa, fb, dsm_xyz, ground_sampler, cfg)
                if not decision["merge"]:
                    if decision.get("reason") not in ("apart",):
                        report.append({"buildings": [int(a.building_id), int(b.building_id)], "merged": False, **decision})
                    continue
                footprint = _closed_union([fa, fb], float(decision.get("gap_m", 0.0)))
                if footprint is None:
                    continue
                keep, other = (a, b) if int(a.building_id) <= int(b.building_id) else (b, a)
                merged = replace(
                    keep,
                    point_indices=np.unique(np.concatenate([np.asarray(a.point_indices), np.asarray(b.point_indices)])),
                    footprint=footprint,
                    facades=list(getattr(a, "facades", []) or []) + list(getattr(b, "facades", []) or []),
                    roof_planes=list(getattr(a, "roof_planes", []) or []) + list(getattr(b, "roof_planes", []) or []),
                    reason=(str(getattr(keep, "reason", "") or "") + f" merged with building {int(other.building_id)}").strip(),
                )
                report.append({"buildings": [int(keep.building_id), int(other.building_id)], "merged": True, **decision,
                               "area_m2": round(float(footprint.area), 2)})
                items[i] = merged
                items.pop(j)
                changed = True
                break
            if changed:
                break
    return items, report


__all__ = ["DEFAULT_ROOF_CLOSURE", "continuous_roof", "merge_split_instances", "roof_closure_settings"]
