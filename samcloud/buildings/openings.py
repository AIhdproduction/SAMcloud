# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Exterior door and window detection on reconstructed LoD2 facades."""

from __future__ import annotations

import numpy as np
from shapely.geometry import box as _box

from samcloud.bim.openings3d.plane_entry import detect_openings_on_plane
from samcloud.buildings.facades import facade_surfaces
from samcloud.drone.contracts import DOOR, WINDOW, Evidence, Opening, PointSet, QAEntry, load_drone_config

DEFAULT_GRID = {"method": "grid", "context_radius_m": 1.0, "grid_m": 0.1, "hole_evidence": True, "min_window_points": 12,
                "pier_min_m": 0.2, "align_tolerance_m": 0.15,
                # narrow mullions (Pfosten) in window bands: from wall points (a column this full) or from measured 3D lines
                "mullion_min_m": 0.1, "mullion_share": 0.8, "min_piece_m": 0.4,
                # window edges snap to measured 3D lines (samcloud/lines3d) in the facade plane
                "line_snap": True, "line_snap_m": 0.15, "line_max_depth_m": 0.35, "line_min_overlap": 0.5,
                "mullion_line_overlap": 0.6,
                # reveal (Leibung) depth from the window/door points behind the facade instead of the assumed wall thickness
                "measure_reveal": False, "reveal_min_points": 20, "reveal_min_m": 0.03, "reveal_max_m": 0.5,
                # Windows keep this distance from a building corner / free facade edge (no window glued to a corner)
                # unless the neighbouring facade has a window at the same corner (a corner window)
                "corner_margin_m": 0.35, "corner_keep_coverage": 0.7, "corner_keep_photo_views": 2,
                # A rectangular hole in well-measured facade points (no window points: dark glass gives no points) is a
                # window when wall points enclose it (ring share), it fills its bounding box and has a window size
                "hole_windows": True, "hole_ring_share": 0.75, "hole_fill": 0.7, "hole_min_m": 0.4, "hole_max_width_m": 3.0,
                "hole_max_height_m": 2.6}


def reveal_depth(points: np.ndarray, classes: np.ndarray, surface, candidate: dict, settings: dict) -> float | None:
    """Measured reveal depth (m) of one opening: median distance behind the facade plane of the window/door-class points
    inside its rectangle (glass and frame sit back in the reveal); None with too few points or outside the plausible range."""
    origin = np.asarray(surface.origin_xy, dtype=float)
    direction = np.asarray(surface.direction_xy, dtype=float)
    direction = direction / np.linalg.norm(direction)
    outward = np.asarray(getattr(surface, "normal_xy", (-direction[1], direction[0])), dtype=float)
    outward = outward / max(float(np.linalg.norm(outward)), 1e-12)
    rel = points[:, :2] - origin
    u, behind, z = rel @ direction, -(rel @ outward), points[:, 2]
    inner_u = 0.2 * (candidate["u1"] - candidate["u0"])
    inner_z = 0.2 * (candidate["z1"] - candidate["z0"])
    chosen = (np.isin(classes, (WINDOW, DOOR)) & (u >= candidate["u0"] + inner_u) & (u <= candidate["u1"] - inner_u)
              & (z >= candidate["z0"] + inner_z) & (z <= candidate["z1"] - inner_z) & (np.abs(behind) <= 0.6))
    if int(chosen.sum()) < int(settings["reveal_min_points"]):
        return None
    depth = float(np.median(behind[chosen]))
    if not float(settings["reveal_min_m"]) <= depth <= float(settings["reveal_max_m"]):
        return None
    return round(depth, 3)


def _opening_config(config) -> dict:
    if config is None:
        return load_drone_config()["openings"]
    return config.get("openings", config)


def _sample_dtm(dtm_sampler, x: float, y: float) -> float:
    try:
        return float(dtm_sampler(x, y))
    except TypeError:
        return float(dtm_sampler((x, y)))


def _reference_height(surface, u0: float, u1: float, dtm_sampler, strip_m: float) -> float | None:
    samples: list[float] = []
    for u in np.linspace(u0, u1, 5):
        for offset in np.linspace(max(0.03, strip_m / 6.0), strip_m, 3):
            xy = surface.origin_xy + surface.direction_xy * u + surface.normal_xy * offset
            try:
                value = _sample_dtm(dtm_sampler, float(xy[0]), float(xy[1]))
            except (TypeError, ValueError, ArithmeticError):
                continue
            if np.isfinite(value):
                samples.append(value)
    return None if not samples else float(np.median(samples))


def grid_settings(cfg: dict) -> dict:
    """`openings` keys of the facade grid detector with defaults (`DEFAULT_GRID`)."""
    return {key: type(value)(cfg.get(key, value)) if not isinstance(value, bool) else bool(cfg.get(key, value)) for key, value in DEFAULT_GRID.items()}


def _with_context(ps: PointSet, model, context: PointSet | None, radius: float) -> PointSet:
    """Building points plus the window/door-class points of the whole cloud near the building.

    Building instances hold only building/roof/facade classes, so the window class the segmentation found on the
    facades is otherwise never seen by the opening detector.
    """
    if context is None or context.classes is None or radius <= 0:
        return ps
    classes = np.asarray(context.classes)
    pick = np.flatnonzero(np.isin(classes, (WINDOW, DOOR)))
    if not len(pick):
        return ps
    vertices = np.asarray(model.vertices, dtype=float)
    lo, hi = vertices[:, :2].min(axis=0) - radius, vertices[:, :2].max(axis=0) + radius
    xyz = np.asarray(context.xyz, dtype=float)[pick]
    pick = pick[(xyz[:, 0] >= lo[0]) & (xyz[:, 0] <= hi[0]) & (xyz[:, 1] >= lo[1]) & (xyz[:, 1] <= hi[1])]
    if not len(pick):
        return ps
    extra = context.subset(pick)
    views = None
    if ps.view_count is not None and extra.view_count is not None:
        views = np.concatenate([np.asarray(ps.view_count), np.asarray(extra.view_count)])
    normals = None
    if ps.normals is not None and extra.normals is not None:
        normals = np.vstack([np.asarray(ps.normals), np.asarray(extra.normals)])
    return PointSet(np.vstack([np.asarray(ps.xyz, dtype=float), np.asarray(extra.xyz, dtype=float)]),
                    np.concatenate([np.asarray(ps.classes), np.asarray(extra.classes)]), normals=normals, view_count=views)


def facade_grid_candidates(points: np.ndarray, classes: np.ndarray, views: np.ndarray | None, surface, settings: dict) -> list[dict]:
    """Window/door rectangles on one facade from window-class points, facade holes and piers.

    A 10 cm (u, z) grid on the facade plane holds the window/door-class points (up to 0.6 m in front of or behind
    the wall: glass and recessed frames) and the other wall points (within 0.2 m).  Windows grow from the
    window-class cells into adjacent holes of a well-measured facade (cells without wall points whose 1 m
    surroundings are measured), so a window is as wide as its hole, not only as its frame points.  Columns of
    wall points inside a candidate (piers between neighbouring windows) split it.  Rectangles are clipped to
    the facade polygon instead of being rejected at its border.
    """
    import scipy.ndimage as ndi
    from shapely.geometry import box

    origin = np.asarray(surface.origin_xy, dtype=float)
    direction = np.asarray(surface.direction_xy, dtype=float)
    direction = direction / np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]])
    length, z_min, z_max = float(surface.length), float(surface.z_min), float(surface.z_max)
    cell = float(settings["grid_m"])
    if length < 2 * cell or z_max - z_min < 2 * cell or len(points) == 0:
        return []
    rel = points[:, :2] - origin
    u, depth, z = rel @ direction, rel @ normal, points[:, 2]
    apron = 0.3  # a candidate reaching this far past the facade end belongs to the next facade or a corner: rejected
    u_start = -apron
    nu, nz = int(np.ceil((length + 2 * apron) / cell)), int(np.ceil((z_max - z_min) / cell))
    within = (u >= -apron) & (u < length + apron) & (z >= z_min) & (z < z_max)
    opening_class = np.isin(classes, (WINDOW, DOOR))
    col = np.clip(((u - u_start) / cell).astype(int), 0, nu - 1)
    row = np.clip(((z - z_min) / cell).astype(int), 0, nz - 1)
    win_sel = within & opening_class & (np.abs(depth) <= 0.6)
    wall_sel = within & ~opening_class & (np.abs(depth) <= 0.2)
    win = np.zeros((nz, nu)); np.add.at(win, (row[win_sel], col[win_sel]), 1.0)
    door = np.zeros((nz, nu)); sel = win_sel & (classes == DOOR); np.add.at(door, (row[sel], col[sel]), 1.0)
    wall = np.zeros((nz, nu)); np.add.at(wall, (row[wall_sel], col[wall_sel]), 1.0)
    vote_views = np.ones(len(points)) if views is None else np.maximum(1.0, np.asarray(views, dtype=float))
    view_max = np.zeros((nz, nu)); np.maximum.at(view_max, (row[win_sel], col[win_sel]), vote_views[win_sel])
    polygon = getattr(surface, "polygon", None)
    inside = np.ones((nz, nu), dtype=bool)
    if polygon is not None and not polygon.is_empty:
        import shapely

        cu, cz = np.meshgrid(u_start + (np.arange(nu) + 0.5) * cell, z_min + (np.arange(nz) + 0.5) * cell)
        inside = shapely.contains_xy(polygon.buffer(cell), cu.ravel(), cz.ravel()).reshape(nz, nu)
    seed = ndi.binary_closing(win > 0, structure=np.ones((3, 3)))
    candidate = seed
    if settings["hole_evidence"]:
        window = max(3, int(round(1.0 / cell)))
        observed = ndi.uniform_filter((wall > 0).astype(float), size=window, mode="constant") >= 0.35
        hole = inside & (wall == 0) & observed
        candidate = seed | (hole & ndi.binary_dilation(seed, iterations=max(1, int(round(0.5 / cell)))))
    candidate = ndi.binary_opening(candidate, structure=np.ones((2, 2)))
    candidate = ndi.binary_fill_holes(candidate)
    labels, count = ndi.label(candidate)
    hole_only = np.zeros_like(candidate)
    if settings["hole_evidence"] and settings.get("hole_windows", False):
        # own components, never merged into a window-point candidate (two windows must not become one)
        hole_only = _hole_windows(hole & ~ndi.binary_dilation(candidate, iterations=2), wall > 0, inside, cell, settings)
        hole_labels, hole_count = ndi.label(hole_only)
        labels = np.where(hole_labels > 0, hole_labels + count, labels)
        count += hole_count
    wall_views = np.zeros((nz, nu)); np.maximum.at(wall_views, (row[wall_sel], col[wall_sel]), vote_views[wall_sel])
    pier = max(1, int(round(float(settings["pier_min_m"]) / cell)))
    mullion = max(1, int(round(float(settings.get("mullion_min_m", 0.1)) / cell)))
    min_piece = max(1, int(round(float(settings.get("min_piece_m", 0.4)) / cell)))
    result: list[dict] = []

    def emit(mask: np.ndarray) -> None:
        rows, cols = np.nonzero(mask)
        if not len(rows):
            return
        r0, r1, c0, c1 = int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1
        win_points = float(win[r0:r1, c0:c1][mask[r0:r1, c0:c1]].sum())
        from_hole = bool(hole_only[r0:r1, c0:c1][mask[r0:r1, c0:c1]].mean() >= 0.5) if hole_only.any() else False
        if win_points < float(settings["min_window_points"]) and not from_hole:
            return
        rect = box(u_start + c0 * cell, z_min + r0 * cell, u_start + c1 * cell, z_min + r1 * cell)
        inside_ok = True
        if polygon is not None and not polygon.is_empty:
            clipped = rect.intersection(polygon)
            # a small overhang (frame points, grid rounding) is clipped; a window reaching well past the facade is not this
            # facade's.  The share decides at a wall corner: a few centimetres of wall more or less must not drop a window
            inside_ok = not clipped.is_empty and (polygon.buffer(0.15).covers(rect) or clipped.area >= 0.8 * rect.area)
            if inside_ok:
                rect = box(*clipped.bounds)
        elif rect.bounds[0] < -0.15 or rect.bounds[2] > length + 0.15:
            inside_ok = False
        u0, z0, u1, z1 = rect.bounds
        views_here = view_max[r0:r1, c0:c1][mask[r0:r1, c0:c1]]
        if from_hole:  # the hole is evidenced by the wall around it: its views are those of the enclosing wall
            ring = ndi.binary_dilation(mask, iterations=2) & ~mask
            views_here = wall_views[ring & (wall_views > 0)]
        doors = float(door[r0:r1, c0:c1].sum())
        result.append({
            "kind": "door" if doors > 0.5 * win_points else "window", "u0": float(u0), "u1": float(u1), "z0": float(z0), "z1": float(z1),
            "points": int(win_points), "views": int(views_here.max()) if len(views_here) else 0,
            "median_views": float(np.median(views_here[views_here > 0])) if (views_here > 0).any() else 0.0,
            "coverage": float(mask[r0:r1, c0:c1].mean()), "score": win_points, "inside": inside_ok, "source": "hole" if from_hole else "grid",
        })

    for component in range(1, count + 1):
        mask = labels == component
        rows, cols = np.nonzero(mask)
        r0, r1, c0, c1 = int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1
        # piers: columns inside the candidate where most rows hold wall points and no window points
        sub_wall = (wall[r0:r1, c0:c1] > 0) & (win[r0:r1, c0:c1] == 0)
        share = sub_wall.mean(axis=0)
        solid = share >= 0.6
        runs, start = [], None
        for index, flag in enumerate(list(solid) + [False]):
            if flag and start is None:
                start = index
            elif not flag and start is not None:
                width = index - start
                strong = bool(share[start:index].max() >= float(settings.get("mullion_share", 0.8)))
                # a pier (>= pier_min_m) splits; a narrow mullion only when its column is this full and both parts stay windows
                if start > 0 and index < len(solid) and (width >= pier or (width >= mullion and strong and start >= min_piece and len(solid) - index >= min_piece)):
                    runs.append((start, index))
                start = None
        if runs:
            cut = mask.copy()
            for a, b in runs:
                cut[:, c0 + a:c0 + b] = False
            parts, number = ndi.label(cut)
            for part in range(1, number + 1):
                emit(parts == part)
        else:
            emit(mask)
    return result


def _hole_windows(hole: np.ndarray, wall: np.ndarray, inside: np.ndarray, cell: float, settings: dict) -> np.ndarray:
    """The facade holes (cells without wall points in a measured facade, no window points next to them) that are a
    window by shape: enclosed by wall points (``hole_ring_share`` of the 2-cell ring around them, never at the facade
    border), filling ``hole_fill`` of their bounding box and ``hole_min_m`` .. ``hole_max_width_m`` x ``hole_max_height_m``
    large.  Returns the cell mask of those holes."""
    import scipy.ndimage as ndi

    out = np.zeros_like(hole)
    labels, count = ndi.label(ndi.binary_opening(hole, structure=np.ones((2, 2))))
    smallest = float(settings["hole_min_m"])
    border = ~ndi.binary_erosion(inside, iterations=2)
    for component in range(1, count + 1):
        mask = labels == component
        rows, cols = np.nonzero(mask)
        height, width = (rows.max() - rows.min() + 1) * cell, (cols.max() - cols.min() + 1) * cell
        if not (smallest <= width <= float(settings["hole_max_width_m"]) and smallest <= height <= float(settings["hole_max_height_m"])):
            continue
        if mask.sum() < float(settings["hole_fill"]) * (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1) or (mask & border).any():
            continue
        ring = ndi.binary_dilation(mask, iterations=2) & ~mask
        if ring.any() and float(wall[ring].mean()) >= float(settings["hole_ring_share"]):
            out |= mask
    return out


def _align_rows(candidates: list[dict], tolerance: float) -> None:
    """Snap sill and head heights of the windows on one facade to shared values (window rows)."""
    for key in ("z0", "z1"):
        values = sorted(range(len(candidates)), key=lambda i: candidates[i][key])
        group: list[int] = []
        for index in values + [None]:
            if index is not None and (not group or candidates[index][key] - candidates[group[0]][key] <= tolerance):
                group.append(index)
                continue
            if len(group) > 1:
                median = float(np.median([candidates[i][key] for i in group]))
                for i in group:
                    candidates[i][key] = median
            group = [index] if index is not None else []


PLANE_ANGLE_DEG = 3.0   # Facade surfaces of one plane (regularised together): normals within this ...
PLANE_OFFSET_M = 0.3    # ... and plane offsets within this


def _regularize_planes(per_surface: list[tuple], cfg: dict) -> None:
    """``openings.regularize``: the accepted openings of all coplanar facade surfaces of a building form one window
    grid: repeated window sizes snap to one size, rows share sill and lintel, stacked windows share their edges
    (:func:`samcloud.buildings.facade_windows.regularize_openings` in a common u frame of the plane), then every window keeps
    ``min_spacing_m`` to its row neighbours (:func:`samcloud.buildings.facade_windows.space_windows`); doors stand on
    their DTM reference.  Changes the candidate dicts in place; an opening the snapping would push into another stays as it was."""
    from samcloud.buildings.facade_windows import regularize_openings, space_windows, window_settings

    settings = {key: cfg[key] for key in ("row_tolerance_m", "column_tolerance_m", "size_tolerance_m") if key in cfg}
    spacing = float(cfg.get("min_spacing_m", window_settings(None)["min_spacing_m"]))  # same gap as the window_overlap check
    cos_limit = float(np.cos(np.radians(PLANE_ANGLE_DEG)))
    planes: list[dict] = []
    for surface, kept, _photo in per_surface:
        if not kept:
            continue
        normal = np.asarray(surface.normal_xy, dtype=float)
        normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
        origin = np.asarray(surface.origin_xy, dtype=float)
        offset = float(normal @ origin)
        plane = next((g for g in planes if float(normal @ g["normal"]) >= cos_limit and abs(offset - g["offset"]) <= PLANE_OFFSET_M), None)
        if plane is None:
            direction = np.asarray(surface.direction_xy, dtype=float)
            plane = {"normal": normal, "offset": offset, "origin": origin, "direction": direction / max(float(np.linalg.norm(direction)), 1e-12),
                     "members": []}
            planes.append(plane)
        plane["members"].append((surface, kept))
    for plane in planes:
        items, frames = [], {}
        for surface, kept in plane["members"]:
            direction = np.asarray(surface.direction_xy, dtype=float)
            direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
            sign = 1.0 if float(direction @ plane["direction"]) >= 0 else -1.0
            shift = float((np.asarray(surface.origin_xy, dtype=float) - plane["origin"]) @ plane["direction"])
            for candidate in kept:
                a, b = shift + sign * candidate["u0"], shift + sign * candidate["u1"]
                key = len(frames)
                frames[key] = (candidate, sign, shift)
                items.append({"kind": candidate["kind"], "u0": min(a, b), "u1": max(a, b), "z0": candidate["z0"], "z1": candidate["z1"], "_key": key})
        if len(items) < 2:
            continue
        regular = regularize_openings(items, settings)
        space_windows(regular, spacing)  # The window spacing rule as the last step on all openings of the plane
        for item in regular:
            candidate, sign, shift = frames[item["_key"]]
            a, b = sign * (item["u0"] - shift), sign * (item["u1"] - shift)
            candidate["u0"], candidate["u1"], candidate["z0"], candidate["z1"] = min(a, b), max(a, b), item["z0"], item["z1"]
        for candidate, _sign, _shift in frames.values():
            if candidate["kind"] == "door" and candidate.get("reference_z") is not None:
                candidate["z0"] = float(candidate["reference_z"])


def _overlaps(a: dict, b: dict) -> bool:
    return min(a["u1"], b["u1"]) > max(a["u0"], b["u0"]) and min(a["z1"], b["z1"]) > max(a["z0"], b["z0"])


def _free_ends(per_surface: list[tuple], join_m: float = 0.35, collinear_deg: float = 15.0) -> dict[tuple[int, int], list[tuple]]:
    """Per (surface position, end 0 = u0 / 1 = u1): the facades meeting there at a corner, ``[(position, end), ...]``;
    ends continued by a collinear facade (one wall split in two surfaces) are missing (no edge there)."""
    ends = []
    for position, (surface, _kept, _photo) in enumerate(per_surface):
        direction = np.asarray(surface.direction_xy, dtype=float)
        direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
        origin = np.asarray(surface.origin_xy, dtype=float)
        for end, u in ((0, 0.0), (1, float(surface.length))):
            ends.append((position, end, origin + direction * u, direction, float(surface.z_min), float(surface.z_max)))
    cos_limit = float(np.cos(np.radians(collinear_deg)))
    out: dict[tuple[int, int], list[tuple]] = {}
    for position, end, point, direction, z0, z1 in ends:
        partners, continued = [], False
        for other, other_end, other_point, other_direction, oz0, oz1 in ends:
            if other == position or float(np.linalg.norm(other_point - point)) > join_m or min(z1, oz1) - max(z0, oz0) <= 0.5:
                continue
            if abs(float(direction @ other_direction)) >= cos_limit:
                continued = True
                break
            partners.append((other, other_end))
        if not continued:
            out[(position, end)] = partners
    return out


def keep_off_corners(per_surface: list[tuple], margin: float, qa: list[QAEntry], building_id: int, *,
                     keep_coverage: float = 0.7, keep_photo_views: int = 2) -> int:
    """Windows of every facade end at least ``margin`` from a building corner / free facade edge (:func:`_free_ends`).
    A window reaching closer is cut back to the margin, or dropped when less than half of it (or under 0.4 m) is left.
    A corner window stays: the facade on the other side of the corner has a window within ``margin`` of the same
    corner whose height range overlaps by half, or the window itself is strongly evidenced (seen in ``keep_photo_views``
    photos / trusted, or its facade hole is filled to ``keep_coverage``).  Returns the number of windows changed."""
    if margin <= 0:
        return 0
    free = _free_ends(per_surface)

    def at_corner(item: dict, end: int, length: float) -> bool:
        return item["u0"] < margin if end == 0 else item["u1"] > length - margin

    changed = 0
    for position, (surface, kept, _photo) in enumerate(per_surface):
        length = float(surface.length)
        for item in list(kept):
            if item.get("kind") == "door":
                continue
            for end in (0, 1):
                if (position, end) not in free or not at_corner(item, end, length):
                    continue
                corner_window = False
                for other, other_end in free[(position, end)]:
                    other_surface, other_kept, _ = per_surface[other]
                    for partner in other_kept:
                        overlap = min(item["z1"], partner["z1"]) - max(item["z0"], partner["z0"])
                        if partner.get("kind") != "door" and at_corner(partner, other_end, float(other_surface.length)) and                                 overlap >= 0.5 * min(item["z1"] - item["z0"], partner["z1"] - partner["z0"]):
                            corner_window = True
                if corner_window or int(item.get("photo_views", 0)) >= keep_photo_views or item.get("trusted")                         or float(item.get("coverage", 0.0)) >= keep_coverage:
                    continue
                width = item["u1"] - item["u0"]
                u0, u1 = (margin, item["u1"]) if end == 0 else (item["u0"], length - margin)
                changed += 1
                if u1 - u0 < max(0.5 * width, 0.4):
                    kept.remove(item)
                    entry = _qa(building_id, surface.facade_index, 2000 + changed, f"window within {margin:.2f} m of a building corner", item)
                    entry.values.update({k: item[k] for k in ("views", "points", "coverage", "photo_views", "source") if k in item})
                    qa.append(entry)
                    break
                item["u0"], item["u1"] = float(u0), float(u1)
    return changed


def _qa(building_id: int, facade_index: int, ordinal: int, reason: str, candidate: dict) -> QAEntry:
    return QAEntry("opening", f"{building_id}:{facade_index}:{ordinal}", reason, {
        "kind": candidate["kind"], "u0": round(candidate["u0"], 3), "u1": round(candidate["u1"], 3),
        "z0": round(candidate["z0"], 3), "z1": round(candidate["z1"], 3),
    })


def load_local_lines(project_dir, frame) -> np.ndarray | None:
    """Measured 3D lines of a project (``samcloud/lines3d``, file of ``config/cad_snap.yml``) in the local frame, (N, 2, 3);
    None when there are none or their frame is unknown.  Lines seen in fewer than 2 views are dropped.  Never raises."""
    try:
        from samcloud.cad_snap.config import load_cad_snap_settings
        from samcloud.cad_snap.lines import load_lines3d
        from samcloud.cad_snap.outdoor import lines_to_local

        raw = load_lines3d(load_cad_snap_settings().lines_file(project_dir))
        if raw is None or not len(raw):
            return None
        local, _reason = lines_to_local(raw, frame)
        if local is None or not len(local):
            return None
        views = np.asarray(local.n_views, dtype=float)
        keep = ~np.isfinite(views) | (views >= 2)
        return np.asarray(local.endpoints, dtype=float)[keep]
    except Exception:  # noqa: BLE001 - windows are found without lines
        return None


def facade_line_segments(lines: np.ndarray | None, surface, settings: dict) -> tuple[np.ndarray, np.ndarray]:
    """3D lines in the plane of one facade as (u, z) segments: ``(vertical (M, 3) u, z_low, z_high; horizontal (K, 3) z, u_low, u_high)``.

    A line counts when both ends lie within ``line_max_depth_m`` of the facade plane and within its length (+0.3 m);
    vertical = at most 15 deg from the plumb line, horizontal = at most 15 deg from level.
    """
    empty = (np.zeros((0, 3)), np.zeros((0, 3)))
    if lines is None or not len(lines):
        return empty
    origin = np.asarray(surface.origin_xy, dtype=float)
    direction = np.asarray(surface.direction_xy, dtype=float)
    direction = direction / np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]])
    ends = np.asarray(lines, dtype=float).reshape(-1, 2, 3)
    rel = ends[:, :, :2] - origin
    u, depth, z = rel @ direction, rel @ normal, ends[:, :, 2]
    length = float(surface.length)
    near = (np.abs(depth) <= float(settings.get("line_max_depth_m", 0.35))).all(axis=1)
    near &= (u >= -0.3).all(axis=1) & (u <= length + 0.3).all(axis=1)
    near &= (z >= float(surface.z_min) - 0.3).all(axis=1) & (z <= float(surface.z_max) + 0.3).all(axis=1)
    du, dz = np.abs(u[:, 1] - u[:, 0]), np.abs(z[:, 1] - z[:, 0])
    span = np.hypot(du, dz)
    vertical = near & (dz >= np.cos(np.radians(15.0)) * np.maximum(span, 1e-9)) & (span >= 0.2)
    horizontal = near & (du >= np.cos(np.radians(15.0)) * np.maximum(span, 1e-9)) & (span >= 0.2)
    v = np.column_stack((u[vertical].mean(axis=1), z[vertical].min(axis=1), z[vertical].max(axis=1))) if vertical.any() else empty[0]
    h = np.column_stack((z[horizontal].mean(axis=1), u[horizontal].min(axis=1), u[horizontal].max(axis=1))) if horizontal.any() else empty[1]
    return v, h


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def snap_to_lines(candidates: list[dict], vertical: np.ndarray, horizontal: np.ndarray, settings: dict) -> list[dict]:
    """Window edges onto measured 3D lines, and window bands split at measured mullions.

    * u0 / u1 move to the nearest vertical line within ``line_snap_m`` that covers ``line_min_overlap`` of the window height,
      z0 / z1 to the nearest horizontal line within ``line_snap_m`` covering that share of its width;
    * a vertical line inside a window (at least ``min_piece_m`` from both sides) that covers ``mullion_line_overlap`` of its
      height is a mullion: the window becomes two (repeated for every such line).
    Every changed candidate records ``line_snap`` (edges moved) / ``mullion_lines`` (splits).
    """
    if not len(vertical) and not len(horizontal):
        return candidates
    tolerance = float(settings.get("line_snap_m", 0.15))
    share = float(settings.get("line_min_overlap", 0.5))
    mullion_share = float(settings.get("mullion_line_overlap", 0.6))
    min_piece = float(settings.get("min_piece_m", 0.4))
    out: list[dict] = []
    for candidate in candidates:
        item = dict(candidate)
        height, width = item["z1"] - item["z0"], item["u1"] - item["u0"]
        moved = []
        for key in ("u0", "u1"):
            if not len(vertical):
                break
            cover = np.array([_overlap(item["z0"], item["z1"], lo, hi) for _u, lo, hi in vertical])
            distance = np.abs(vertical[:, 0] - item[key])
            ok = (cover >= share * height) & (distance <= tolerance)
            if ok.any():
                best = int(np.flatnonzero(ok)[np.argmin(distance[ok])])
                item[key] = float(vertical[best, 0])
                moved.append(key)
        for key in ("z0", "z1"):
            if not len(horizontal):
                break
            cover = np.array([_overlap(item["u0"], item["u1"], lo, hi) for _z, lo, hi in horizontal])
            distance = np.abs(horizontal[:, 0] - item[key])
            ok = (cover >= share * width) & (distance <= tolerance)
            if ok.any():
                best = int(np.flatnonzero(ok)[np.argmin(distance[ok])])
                item[key] = float(horizontal[best, 0])
                moved.append(key)
        if item["u1"] - item["u0"] < 0.2 or item["z1"] - item["z0"] < 0.2:
            item = dict(candidate)  # a snap must never collapse a window
            moved = []
        if moved:
            item["line_snap"] = moved
        cuts: list[float] = []
        if len(vertical):
            height = item["z1"] - item["z0"]
            for u, lo, hi in vertical:
                if item["u0"] + min_piece <= u <= item["u1"] - min_piece and _overlap(item["z0"], item["z1"], lo, hi) >= mullion_share * height:
                    if all(abs(u - other) >= min_piece for other in cuts):
                        cuts.append(float(u))
        if not cuts:
            out.append(item)
            continue
        bounds = [item["u0"], *sorted(cuts), item["u1"]]
        total = item["u1"] - item["u0"]
        for left, right in zip(bounds[:-1], bounds[1:]):
            piece = dict(item, u0=float(left), u1=float(right), mullion_lines=len(cuts))
            piece["points"] = int(round(item["points"] * (right - left) / total))
            piece["score"] = float(item["score"]) * (right - left) / total
            out.append(piece)
    return out


def opening_records(openings: list[Opening], surfaces: list) -> list[dict]:
    """Where the accepted openings of a model stand (local frame), to find or place them on another model of the house."""
    by_index = {int(surface.facade_index): surface for surface in surfaces}
    records = []
    for item in openings:
        surface = by_index.get(int(item.facade_index))
        if surface is not None and item.status in ("ok", "warning"):
            xy = np.asarray(surface.origin_xy, float) + np.asarray(surface.direction_xy, float) * (item.u0 + item.u1) / 2
            records.append({"kind": item.kind, "middle": [float(xy[0]), float(xy[1]), float(item.z0 + item.z1) / 2], "width": float(item.u1 - item.u0),
                            "height": float(item.z1 - item.z0), "along": [float(value) for value in surface.direction_xy],
                            "views": int(item.evidence.views), "points": int(item.evidence.points)})
    return records


CARRY_SAME_M = 0.8       # an opening of the new model this close to a former one is that opening
CARRY_REACH_M = 1.0      # a former opening moves at most this far across onto a wall ...
CARRY_SHIFT_M = 0.6      # ... and this far along it, to stand clear of its ends
CARRY_WIDTH_SHARE = 0.6  # ... and becomes at most this much narrower at a short wall


def carry_openings(records: list[dict], openings: list[Opening], surfaces: list) -> tuple[list[Opening], list[dict]]:
    """Openings measured on a former model of the house (:func:`opening_records`) that ``openings`` lacks, placed on the
    nearest wall of the same direction, and the records no wall can carry.  A straightened wall may stand further off the
    window points than the detector reaches, or end at a corner inside the window."""
    from shapely.geometry import box

    present = [np.array(item["middle"]) for item in opening_records(openings, surfaces)]
    carried, lost = [], []
    for record in records:
        middle = np.array(record["middle"])
        if any(np.linalg.norm(other - middle) < CARRY_SAME_M for other in present):
            continue
        z0, z1 = middle[2] - record["height"] / 2, middle[2] + record["height"] / 2
        best = None
        for surface in surfaces:
            direction = np.asarray(surface.direction_xy, float)
            offset = middle[:2] - np.asarray(surface.origin_xy, float)
            across = abs(float(offset[0] * direction[1] - offset[1] * direction[0]))
            width = min(record["width"], float(surface.length) - 0.1)
            if abs(float(direction @ record["along"])) < 0.9 or across > CARRY_REACH_M or width < CARRY_WIDTH_SHARE * record["width"]:
                continue
            centre = float(np.clip(offset @ direction, width / 2 + 0.05, float(surface.length) - width / 2 - 0.05))
            shift = abs(centre - float(offset @ direction))
            if shift > CARRY_SHIFT_M or not surface.polygon.buffer(0.02).covers(box(centre - width / 2, z0, centre + width / 2, z1)):
                continue
            if best is None or across + shift < best[0]:
                best = across + shift, surface, centre - width / 2, centre + width / 2
        if best is None:
            lost.append(record)
            continue
        _, surface, u0, u1 = best
        if any(item.facade_index == surface.facade_index and item.u0 < u1 and u0 < item.u1 and item.z0 < z1 and z0 < item.z1 for item in [*openings, *carried]):
            continue  # another opening stands there already
        present.append(np.r_[np.asarray(surface.origin_xy, float) + np.asarray(surface.direction_xy, float) * (u0 + u1) / 2, middle[2]])
        carried.append(Opening(building_id=surface.building_id, facade_index=surface.facade_index, kind=record["kind"], u0=u0, u1=u1, z0=z0, z1=z1,
                               evidence=Evidence(views=record["views"], points=record["points"], notes={"source": "first_roof"}), status="warning",
                               reason="measured on the first roof, placed on the nearest wall"))
    return carried, lost


PARALLEL_REACH_M = 0.3      # openings on parallel wall pieces closer than this ...
PARALLEL_SAME_SHARE = 0.3   # ... that share this much of the smaller width and height are one opening, seen on both


def _one_per_parallel_walls(openings: list[Opening], surfaces: list, qa: list[QAEntry]) -> list[Opening]:
    """Of openings that cover each other on parallel wall pieces only the one on the wall with the most window points.  The
    pieces may face each other: no house and no gap is this thin, the same points were seen from both."""
    by_index = {int(surface.facade_index): surface for surface in surfaces}
    wall_points: dict[int, int] = {}
    for item in openings:
        wall_points[item.facade_index] = wall_points.get(item.facade_index, 0) + int(item.evidence.points)
    kept: list[tuple] = []
    for item in sorted(openings, key=lambda item: (wall_points[item.facade_index], item.evidence.points), reverse=True):
        surface = by_index[int(item.facade_index)]
        origin, direction, normal = (np.asarray(value, float) for value in (surface.origin_xy, surface.direction_xy, surface.normal_xy))
        ends = [origin + direction * u for u in (item.u0, item.u1)]
        twin = False
        for other, (start, along, outward) in kept:
            if other.facade_index == item.facade_index or abs(outward @ normal) < 0.97:  # not parallel (15 deg)
                continue
            u0, u1 = sorted(float((end - start) @ along) for end in ends)
            across = abs(float((ends[0] + ends[1]) / 2 @ outward - start @ outward))
            twin |= (across < PARALLEL_REACH_M
                     and _overlap(u0, u1, other.u0, other.u1) > PARALLEL_SAME_SHARE * min(u1 - u0, other.u1 - other.u0)
                     and _overlap(item.z0, item.z1, other.z0, other.z1) > PARALLEL_SAME_SHARE * min(item.z1 - item.z0, other.z1 - other.z0))
        if twin:
            qa.append(_qa(item.building_id, item.facade_index, len(qa) + 1, "same opening on a parallel wall", vars(item)))
        else:
            kept.append((item, (origin, direction, normal)))
    chosen = {id(item) for item, _ in kept}
    return [item for item in openings if id(item) in chosen]


def detect_building_openings(ps: PointSet, model, facades, *, dtm_sampler, config=None, context_points: PointSet | None = None,
                             lines: np.ndarray | None = None, photo: dict | None = None, surfaces=None) -> tuple[list[Opening], list[QAEntry]]:
    """Return plausible outdoor openings and QA entries for every rejected candidate (``surfaces``: walls to search, default those of the model).

    `context_points` (the whole working cloud) adds the window/door-class points near the building; with
    `openings.method: grid` (default) the facade grid detector (window points + facade holes + piers) is used,
    `plane` keeps the previous labelled-component detector.  `lines` (measured 3D lines in the local frame, (N, 2, 3),
    :func:`load_local_lines`) snap the window edges and split window bands at measured mullions (`openings.line_snap`).
    `photo` (per facade index, :meth:`samcloud.buildings.facade_photos.FacadePhotoDetector.detect`) adds the windows /
    doors SAM3 labelled on the rectified facade photos (`openings.photo`, merged by
    :func:`samcloud.buildings.facade_photos.merge_photo_candidates`).
    """
    cfg = _opening_config(config)
    grid = grid_settings(cfg)
    photo_cfg = None
    if photo:
        from samcloud.buildings.facade_photos import align_columns, facade_point_frame, merge_photo_candidates, photo_settings

        photo_cfg = photo_settings(cfg.get("photo"))
    ps = _with_context(ps, model, context_points, float(grid["context_radius_m"]))
    surfaces = facade_surfaces(model, facades) if surfaces is None else surfaces
    points = np.asarray(ps.xyz, dtype=float)
    labels = np.asarray(ps.classes)
    view_count = None if ps.view_count is None else np.asarray(ps.view_count)
    openings: list[Opening] = []
    qa: list[QAEntry] = []
    per_surface: list[tuple] = []
    for surface in surfaces:
        if grid["method"] == "grid":
            candidates = facade_grid_candidates(points, labels, view_count, surface, grid)
        else:
            candidates = detect_openings_on_plane(points, labels, view_count, surface, config=cfg)
        facade_photo = (photo or {}).get(int(surface.facade_index)) if photo_cfg is not None else None
        if facade_photo is not None:
            rects = []
            for rect in facade_photo.get("rects", []):  # photo rectangles clipped to the facade polygon
                clipped = surface.polygon.intersection(_box(rect["u0"], rect["z0"], rect["u1"], rect["z1"]))
                if not clipped.is_empty and clipped.area > 0.5 * (rect["u1"] - rect["u0"]) * (rect["z1"] - rect["z0"]):
                    x0, y0, x1, y1 = clipped.bounds
                    rect = {**rect, "u0": x0, "z0": y0, "u1": x1, "z1": y1}
                    # The classic (CPU) facade-ortho detector only ADDS openings the point grid missed; it never
                    # reshapes a grid opening (its rectangles are single sashes / panes as often as whole windows)
                    if rect.get("source") == "ortho_classic" and any(min(rect["u1"], g["u1"]) > max(rect["u0"], g["u0"])
                                                                     and min(rect["z1"], g["z1"]) > max(rect["z0"], g["z0"]) for g in candidates):
                        continue
                    rects.append(rect)
            candidates, photo_rejected = merge_photo_candidates(candidates, rects, facade_point_frame(points, labels, surface), photo_cfg,
                                                                seen=facade_photo.get("seen"), pier_min_m=float(grid["pier_min_m"]), grid_settings=grid)
            for ordinal, (reason, item) in enumerate(photo_rejected, start=1):
                qa.append(_qa(model.building_id, surface.facade_index, 1000 + ordinal, reason, {**item, "source": item.get("source", "photo")}))
        if grid["line_snap"] and lines is not None and len(lines) and candidates:
            vertical, horizontal = facade_line_segments(lines, surface, grid)
            candidates = snap_to_lines(candidates, vertical, horizontal, grid)
        accepted: list[dict] = []
        for ordinal, candidate in enumerate(candidates, start=1):
            width, height = candidate["u1"] - candidate["u0"], candidate["z1"] - candidate["z0"]
            area = width * height
            if not candidate["inside"]:
                qa.append(_qa(model.building_id, surface.facade_index, ordinal, "opening extends outside facade polygon", candidate))
                continue
            photo_confirmed = photo_cfg is not None and (int(candidate.get("photo_views", 0)) >= int(photo_cfg["min_photo_views"]) or bool(candidate.get("trusted")))
            max_area = max(float(cfg["max_area_m2"]), float(photo_cfg["max_area_m2"])) if photo_confirmed else float(cfg["max_area_m2"])
            if not float(cfg["min_area_m2"]) <= area <= max_area:
                qa.append(_qa(model.building_id, surface.facade_index, ordinal, f"area {area:.2f} m2 outside configured range", candidate))
                continue
            aspect = width / max(height, 1e-9)
            max_aspect = max(5.0, float(photo_cfg["max_aspect"])) if photo_confirmed else 5.0
            if not 0.2 <= aspect <= max_aspect:
                qa.append(_qa(model.building_id, surface.facade_index, ordinal, f"aspect ratio {aspect:.2f} outside 0.2-{max_aspect:g}", candidate))
                continue
            if candidate["views"] < int(cfg["min_views"]) and not photo_confirmed:
                qa.append(_qa(model.building_id, surface.facade_index, ordinal, f"only {candidate['views']} views, need {cfg['min_views']}", candidate))
                continue
            reference = _reference_height(surface, candidate["u0"], candidate["u1"], dtm_sampler, float(cfg["reference_strip_m"]))
            if reference is None:
                qa.append(_qa(model.building_id, surface.facade_index, ordinal, "no valid DTM reference in facade strip", candidate))
                continue
            candidate["reference_z"] = reference
            clearance = candidate["z0"] - reference
            candidate["status"] = "ok"
            candidate["reason"] = ""
            if candidate["kind"] == "door":
                if abs(clearance) > float(cfg["door_bottom_tolerance_m"]):
                    if clearance >= float(cfg["window_min_sill_m"]):
                        candidate["kind"] = "window"
                        candidate["status"] = "warning"
                        candidate["reason"] = f"floating door bottom {clearance:.2f} m above DTM; reclassified as window"
                    else:
                        qa.append(_qa(model.building_id, surface.facade_index, ordinal, f"floating door bottom {clearance:.2f} m above DTM", candidate))
                        continue
            elif clearance < float(cfg["window_min_sill_m"]) and not (candidate.get("trusted") and clearance >= 0.0):
                # No sill minimum for a trusted ortho window above the terrain (band facades: glass to the plinth)
                qa.append(_qa(model.building_id, surface.facade_index, ordinal, f"window sill {clearance:.2f} m below minimum", candidate))
                continue
            accepted.append(candidate)
        if grid["method"] == "grid" and accepted:
            _align_rows([item for item in accepted if item["kind"] == "window"], float(grid["align_tolerance_m"]))
            if facade_photo is not None and photo_cfg["align_columns"]:
                align_columns(accepted, float(grid["align_tolerance_m"]))
        kept: list[dict] = []
        for candidate in sorted(accepted, key=lambda item: item["score"], reverse=True):
            if any(_overlaps(candidate, other) for other in kept):
                qa.append(_qa(model.building_id, surface.facade_index, len(qa) + 1, "overlaps stronger opening", candidate))
                continue
            kept.append(candidate)
        per_surface.append((surface, kept, facade_photo))
    if bool(cfg.get("regularize", False)):  # One window grid per facade plane (all coplanar surfaces together)
        _regularize_planes(per_surface, cfg)
    keep_off_corners(per_surface, float(grid["corner_margin_m"]), qa, model.building_id,
                     keep_coverage=float(grid["corner_keep_coverage"]), keep_photo_views=int(grid["corner_keep_photo_views"]))
    for surface, kept, facade_photo in per_surface:
        for candidate in sorted(kept, key=lambda item: (item["u0"], item["z0"])):
            notes = {"median_views": round(candidate["median_views"], 2), "coverage": round(candidate["coverage"], 3), "reference_z": round(candidate["reference_z"], 3)}
            if facade_photo is not None:
                notes.update({"source": str(candidate.get("source", "grid")), "photo_views": int(candidate.get("photo_views", 0))})
            if grid["measure_reveal"]:
                depth = reveal_depth(points, labels, surface, candidate, grid)
                if depth is not None:
                    notes["reveal_depth_m"] = depth
            evidence = Evidence(views=int(candidate["views"]), points=int(candidate["points"]), notes=notes)
            openings.append(Opening(
                building_id=model.building_id, facade_index=surface.facade_index, kind=candidate["kind"],
                u0=candidate["u0"], u1=candidate["u1"], z0=candidate["z0"], z1=candidate["z1"],
                evidence=evidence, status=candidate["status"], reason=candidate["reason"],
            ))
    openings += carry_openings((getattr(model, "heights", None) or {}).get("first_openings") or [], openings, surfaces)[0]
    return _one_per_parallel_walls(openings, surfaces, qa), qa
