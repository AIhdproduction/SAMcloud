# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Green roofs are no ground: planted roof points never feed the DTM, the lawn ground or the TIN.

The terrain step already re-interpolates the DTM inside the building footprints (:mod:`samcloud.terrain.footprints`), which
keeps the planted roof out of the terrain.  This module closes the two gaps that remain: green roof that reaches beyond the
instance footprint (up to ``buildings.green_roof.buffer_m``), and the low-vegetation points of the roof that would otherwise
feed the lawn ground of :func:`samcloud.terrain.clean.lawn_ground_dtm`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


def green_roof_exclusion(xyz: np.ndarray, classes: np.ndarray, instances: Iterable, dtm: np.ndarray, bounds, resolution: float,
                         settings: Mapping | None = None) -> tuple[np.ndarray, list, dict[str, Any]]:
    """``(bool mask over xyz of the green-roof points, polygons of the green roof outside the instance footprints, report)``.

    ``dtm``: terrain with the footprints already re-interpolated (the height above ground of a roof cell is measured on it)."""
    from samcloud.buildings.green_roof import ROOF_REFERENCE_CODES, find_green_roof, green_roof_settings

    cfg = green_roof_settings(settings)
    mask = np.zeros(len(xyz), dtype=bool)
    report: dict[str, Any] = {"enabled": bool(cfg["enabled"]), "points": 0, "area_m2": 0.0, "outside_footprint_m2": 0.0}
    extra: list = []
    if not cfg["enabled"] or not len(xyz):
        return mask, extra, report
    z = np.asarray(dtm, dtype=float)
    if not np.isfinite(z).any():
        return mask, extra, report
    from scipy import ndimage

    if not np.isfinite(z).all():
        z = z[tuple(ndimage.distance_transform_edt(~np.isfinite(z), return_distances=False, return_indices=True))]
    xmin, _ymin, _xmax, ymax = map(float, bounds)

    def ground(xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        col = np.clip(np.floor((xy[:, 0] - xmin) / resolution).astype(int), 0, z.shape[1] - 1)
        row = np.clip(np.floor((ymax - xy[:, 1]) / resolution).astype(int), 0, z.shape[0] - 1)
        return z[row, col]

    order_x = np.asarray(xyz[:, 0])
    for item in instances:
        footprint = getattr(item, "footprint", None)
        if footprint is None or footprint.is_empty:
            continue
        margin = float(cfg["buffer_m"]) + 3.0
        x0, y0, x1, y1 = footprint.bounds
        box = np.flatnonzero((order_x >= x0 - margin) & (order_x <= x1 + margin) & (xyz[:, 1] >= y0 - margin) & (xyz[:, 1] <= y1 + margin))
        if not len(box):
            continue
        indices = np.asarray(getattr(item, "point_indices", []), dtype=int)
        own = xyz[indices][np.isin(classes[indices], ROOF_REFERENCE_CODES)] if len(indices) else None
        found = find_green_roof(xyz[box], classes[box], footprint, ground, cfg, roof_xyz=own)
        if not found["points"]:
            continue
        mask[box[found["mask"]]] = True
        report["points"] += int(found["points"])
        report["area_m2"] += float(found["area_m2"])
        outside = found["polygon"].difference(footprint)
        if not outside.is_empty and outside.area >= 0.2:
            extra.extend(part for part in getattr(outside, "geoms", [outside]) if part.geom_type == "Polygon" and part.area >= 0.2)
            report["outside_footprint_m2"] += float(outside.area)
    report["area_m2"] = round(report["area_m2"], 2)
    report["outside_footprint_m2"] = round(report["outside_footprint_m2"], 2)
    return mask, extra, report


__all__ = ["green_roof_exclusion"]
