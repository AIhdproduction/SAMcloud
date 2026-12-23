# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Point-cloud evidence on the wall lines (one streaming pass over the classified cloud).

Per wall line five count grids (wall / window / door / other / any point inside the wall band) are filled at
the cell size of the detection grid; the same pass collects a voxel-thinned copy of the cloud for the
photograph occlusion buffers and the voxel-thinned mid-height door-class points around the wall lines
(door leaves, :mod:`.leaves`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from samcloud.dxf.cancel import Cancelled
from samcloud.bim.plan_model import BuildingPlan
from samcloud.dxf.las_source import Frame, iter_source_chunks

from .config import Settings
from .walls import WallLine, grid_shape

ProgressFn = Callable[[float, str], None]
CHUNK_SIZE = 1_000_000
_KEY_OFFSET = 1 << 20
GLAZING_START_M = 0.3  # the glass band beyond a wall end starts this close to it (the plan wall stops at the jamb)
GLAZING_GAP_M = 0.2  # window-class columns this far apart still belong to one band (frame posts, mullions, glass returns)
GLAZING_MIN_WIDTH_M = 0.3  # a narrower band is a crossing wall's glass seen end-on at a corner (or a stray frame), no window band
GLAZING_COLUMN_MIN_CELLS = 2  # a column belongs to the band with window points in at least this many cells (single stray points do not)
GLAZING_MAX_SOLID_SHARE = 0.35  # at most this share of the band's cells hold wall- or other-class points (glass is mostly empty; a room
# behind a door jamb has its wall, cabinets and furniture there)
GLAZING_MIN_ROWS_M = 0.35  # one column of the band holds window points over at least this height (a frame post / glazing, no stray points)
GLAZING_MARGIN_M = 0.25  # the continued line runs this far beyond the band, so its far jamb lies inside the grid (no artificial end)


@dataclass
class PointEvidence:
    """``grids[line_id]`` = {wall, win, door, other, any} int32 (nv, nu) plus the thinned world cloud.

    ``any`` counts every point of every class in the wall band (ceiling and floor included); ``door_points`` are
    the voxel-thinned door-class points between ``points.leaf_z_m`` near a wall line, (N, 3) = plan x, plan y in
    metres (plan units / units_per_metre) and height above the floor in metres.
    """

    grids: dict[str, dict[str, np.ndarray]]
    cloud: np.ndarray | None = None  # (N, 3) float64, source frame, voxel-thinned
    door_points: np.ndarray | None = None
    point_count: int = 0
    classes_present: dict[str, int] = field(default_factory=dict)


def _voxel_keys(local: np.ndarray, voxel_units: float) -> np.ndarray:
    cells = np.floor(local / voxel_units).astype(np.int64) + _KEY_OFFSET
    return (cells[:, 0] << 42) + (cells[:, 1] << 21) + cells[:, 2]


def collect_point_evidence(
    source: Path,
    lines: list[WallLine],
    plan: BuildingPlan,
    frame: Frame,
    config: Settings,
    *,
    want_cloud: bool,
    progress: ProgressFn | None = None,
    cancel: Callable[[], bool] | None = None,
) -> PointEvidence:
    """Stream ``source`` (classified PLY/LAS) once and fill the per-line grids (and the thinned cloud)."""
    upm = plan.units_per_metre
    cell = float(config.grid.cell_m)
    cfg = config.points
    codes = {"wall": cfg.wall_code, "win": cfg.window_code, "door": cfg.door_code}
    structural = np.asarray([cfg.wall_code, cfg.ceiling_code, cfg.floor_code, cfg.door_code, cfg.window_code], dtype=np.uint8)
    shapes = {line.id: grid_shape(line, plan, cell) for line in lines}
    grids = {line.id: {name: np.zeros(shapes[line.id], dtype=np.int32) for name in ("wall", "win", "door", "other", "any")} for line in lines}
    half_band = {line.id: line.thickness / upm / 2.0 + cfg.band_margin_m for line in lines}
    thinned_xyz: list[np.ndarray] = []
    thinned_keys: list[np.ndarray] = []
    leaf_xyz: list[np.ndarray] = []
    leaf_keys: list[np.ndarray] = []
    leaf_voxel = float(cfg.leaf_voxel_m)
    leaf_z0, leaf_z1 = (float(value) for value in cfg.leaf_z_m)
    leaf_reach = float(cfg.leaf_reach_m) * upm
    total = 0
    present: dict[str, int] = {}
    voxel_units = float(config.vote.cloud_voxel_m) * upm
    vertex_total = max(1, _vertex_hint(source))
    for chunk in iter_source_chunks(source, CHUNK_SIZE, cancel=None, stage="Streaming points for openings"):
        if cancel is not None and cancel():
            raise Cancelled("Opening refinement cancelled")
        xyz = np.column_stack((chunk.x, chunk.y, chunk.z))
        classes = np.asarray(chunk.classification, dtype=np.uint8)
        local = frame.to_local(xyz)
        total += len(xyz)
        for code in np.unique(classes):
            present[str(int(code))] = present.get(str(int(code)), 0) + int((classes == code).sum())
        if want_cloud:
            keys = _voxel_keys(local, voxel_units)
            _, first = np.unique(keys, return_index=True)
            thinned_xyz.append(xyz[first])
            thinned_keys.append(keys[first])
        height_m = (local[:, 2] - plan.floor_z) / upm
        near_door = (classes == cfg.door_code) & (height_m > leaf_z0) & (height_m < leaf_z1)
        if near_door.any():
            door_xy = local[near_door, :2]
            reach = np.zeros(len(door_xy), dtype=bool)
            for line in lines:
                relative = door_xy - line.a
                reach |= (np.abs(relative @ line.n) < leaf_reach) & ((relative @ line.d) > -leaf_reach) & ((relative @ line.d) < line.length + leaf_reach)
            if reach.any():
                chosen = np.column_stack((door_xy[reach] / upm, height_m[near_door][reach]))
                keys = _voxel_keys(chosen, leaf_voxel)
                _, first = np.unique(keys, return_index=True)
                leaf_xyz.append(chosen[first])
                leaf_keys.append(keys[first])
        order = np.argsort(local[:, 0])  # each line looks only at the points in its own x range (many lines, dense scans)
        local, classes, height_m = local[order], classes[order], height_m[order]
        for line in lines:
            nv, nu = shapes[line.id]
            ends_x = line.a[0] + line.d[0] * np.asarray((0.0, nu * cell * upm))
            margin = abs(line.n[0]) * half_band[line.id] * upm + 1e-6 * upm
            window = slice(*np.searchsorted(local[:, 0], (ends_x.min() - margin, ends_x.max() + margin)))
            relative = local[window, :2] - line.a
            along = (relative @ line.d) / upm
            across = np.abs(relative @ line.n) / upm
            mask = (across < half_band[line.id]) & (along > 0) & (along < nu * cell)
            if not mask.any():
                continue
            iu = (along[mask] / cell).astype(np.int64)
            iv = (height_m[window][mask] / cell).astype(np.int64)
            inside = (iv >= 0) & (iv < nv) & (iu >= 0) & (iu < nu)
            flat = (iv * nu + iu)[inside]
            cls = classes[window][mask][inside]
            targets = {name: cls == code for name, code in codes.items()}
            targets["other"] = ~np.isin(cls, structural)
            targets["any"] = np.ones(len(cls), dtype=bool)
            for name, selected in targets.items():
                if selected.any():
                    grids[line.id][name] += np.bincount(flat[selected], minlength=nv * nu).reshape(nv, nu).astype(np.int32)
        if progress is not None:
            progress(min(1.0, total / vertex_total), f"Reading points {total / 1e6:.1f} M")
    cloud = None
    if want_cloud and thinned_xyz:
        merged = np.concatenate(thinned_xyz)
        keys = np.concatenate(thinned_keys)
        _, first = np.unique(keys, return_index=True)
        cloud = merged[np.sort(first)]
    door_points = np.zeros((0, 3))
    if leaf_xyz:
        merged = np.concatenate(leaf_xyz)
        _, first = np.unique(np.concatenate(leaf_keys), return_index=True)
        door_points = merged[np.sort(first)]
    return PointEvidence(grids=grids, cloud=cloud, door_points=door_points, point_count=total, classes_present=present)


def _vertex_hint(source: Path) -> int:
    """Vertex count for the progress fraction (PLY header); 0 when unknown."""
    try:
        from samcloud.engine.export_las import read_ply_header

        return int(read_ply_header(source)[1])
    except Exception:  # noqa: BLE001 - progress hint only
        return 0


def glazing_strips(lines: list[WallLine], config: Settings) -> list[WallLine]:
    """Probe strips of ``points_only.glazing_probe_m`` before and after each wall line (ids ``<line>`` + "<" / ">").

    Collected in the same streaming pass as the lines, they show whether a glass band continues beyond a wall end
    (:func:`extend_over_glazing`).  The end strip starts where the line's own grid ends, so the columns join seamlessly.  A
    strip stops at the first crossing wall line (a corner: glass beyond it belongs to that wall, seen end-on) and at the next
    collinear line of the same wall (it scans its own stretch).
    """
    from dataclasses import replace

    from shapely.geometry import LineString, Point

    reach = float(getattr(config.points_only, "glazing_probe_m", 0.0) or 0.0)
    cell = float(config.grid.cell_m)
    count = int(round(reach / cell))
    if count <= 0:
        return []
    strips = []
    for line in lines:
        upm = line.length / line.length_m if line.length_m > 0 else 1.0
        # crossing lines and the next collinear line of the same wall (that one scans its own stretch)
        crossing = [LineString([tuple(other.a), tuple(other.a + other.d * other.length)]).buffer(other.thickness / 2.0, cap_style=3)
                    for other in lines if other is not line and (abs(float(line.d[0] * other.d[1] - line.d[1] * other.d[0])) > 0.5
                                                                 or abs(float((other.a - line.a) @ line.n)) < float(config.walls.merge_offset_m) * upm)]
        grid_end = round(line.length_m / cell) * cell * upm
        for suffix, origin, sign in (("<", line.a, -1.0), (">", line.a + line.d * grid_end, 1.0)):
            ray = LineString([tuple(origin), tuple(origin + sign * line.d * count * cell * upm)])
            hits = [ray.intersection(shape) for shape in crossing]
            free = min([float(ray.project(Point(xy))) for hit in hits if not hit.is_empty for part in getattr(hit, "geoms", [hit]) for xy in part.coords]
                       + [count * cell * upm])
            cells = int(free / upm / cell + 1e-9)
            if cells <= 0:
                continue
            start = origin - line.d * cells * cell * upm if sign < 0 else origin
            strips.append(replace(line, id=f"{line.id}{suffix}", a=start, length=cells * cell * upm, length_m=cells * cell))
    return strips


def _glazing_columns(strip: dict[str, np.ndarray], config: Settings) -> int:
    """Columns (counted outward from the wall end) a glass band covers in a probe strip's grids [v, u]; 0 when none.

    The band starts within ``GLAZING_START_M`` of the wall end, its columns hold window points in at least
    ``GLAZING_COLUMN_MIN_CELLS`` cells (gaps up to ``GLAZING_GAP_M``), it is at least ``GLAZING_MIN_WIDTH_M`` wide with a column
    of window points over ``GLAZING_MIN_ROWS_M``, window points reach ``points_only.window_evidence_density`` per cell and
    outnumber door points ``points_only.glazed_door_dominance`` times, and at most ``GLAZING_MAX_SOLID_SHARE`` of its cells hold
    wall- or other-class points.
    """
    cfg = config.points_only
    cell = float(config.grid.cell_m)
    rows = (strip["win"] > 0).sum(0)
    seen = np.flatnonzero(rows >= GLAZING_COLUMN_MIN_CELLS)
    if seen.size == 0 or seen[0] * cell > GLAZING_START_M:
        return 0
    last = int(seen[0])
    for column in seen[1:]:
        if (column - last - 1) * cell > GLAZING_GAP_M:
            break
        last = int(column)
    band = slice(int(seen[0]), last + 1)
    if (band.stop - band.start) * cell < GLAZING_MIN_WIDTH_M or int(rows[band].max()) * cell < GLAZING_MIN_ROWS_M:
        return 0
    win, door = int(strip["win"][:, band].sum()), int(strip["door"][:, band].sum())
    cells = strip["win"][:, band].size
    if win / cells < float(cfg.window_evidence_density) or win < float(getattr(cfg, "glazed_door_dominance", 0.0)) * max(door, 1):
        return 0
    if float(((strip["wall"][:, band] > 0) | (strip["other"][:, band] > 0)).mean()) > GLAZING_MAX_SOLID_SHARE:
        return 0
    return min(len(rows), last + 1 + int(round(GLAZING_MARGIN_M / cell)))


def extend_over_glazing(lines: list[WallLine], grids: dict[str, dict[str, np.ndarray]], config: Settings) -> list[WallLine]:
    """Continue each wall line over a glass band beyond its ends (window-class points in the probe strips).

    The 2D plan stops a wall where its points stop, and glass returns hardly any: a window band in the last stretch of a
    wall (a stairwell facade) then has no wall line and no grid.  The continuation counts as padding (an artificial end).
    The probe grids are removed from ``grids``; the grids of continued lines get the kept strip columns.  Lines without a
    band beyond their ends are returned unchanged with their grids untouched.
    """
    from .walls import _extended

    cell = float(config.grid.cell_m)
    result = []
    for line in lines:
        before, after = grids.pop(f"{line.id}<", None), grids.pop(f"{line.id}>", None)
        keep_start = _glazing_columns({name: grid[:, ::-1] for name, grid in before.items()}, config) if before else 0
        keep_end = _glazing_columns(after, config) if after else 0
        if not keep_start and not keep_end:
            result.append(line)
            continue
        own = grids[line.id]
        columns = next(iter(own.values())).shape[1]
        parts = [lambda name: before[name][:, before[name].shape[1] - keep_start:]] if keep_start else []
        parts += [lambda name: own[name]] + ([lambda name: after[name][:, :keep_end]] if keep_end else [])
        grids[line.id] = {name: np.hstack([part(name) for part in parts]) for name in own}
        upm = line.length / line.length_m if line.length_m > 0 else 1.0
        end_m = columns * cell - line.length_m + keep_end * cell  # the grid ends at ``columns`` cells, not exactly at the line end
        result.append(_extended(line, keep_start * cell * upm, end_m * upm, upm))
    return result
