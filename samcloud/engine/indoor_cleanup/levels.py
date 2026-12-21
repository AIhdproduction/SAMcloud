# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Level steps: L1 floor/ceiling level membership and U1c (vertical ceiling points on a wall plane)."""

from __future__ import annotations

import numpy as np

from samcloud.engine.indoor_cleanup.common import (
    Context, StepResult, in_box_xy, lookup, secondary_floor_levels, voxel_components,
)


def strip_shape(xy: np.ndarray, cell: float) -> tuple[float, float]:
    """(thickness, length) in metres of a point set seen from above.

    thickness = 2 x the 95th percentile of the distance transform of the occupied ``cell`` raster (one-cell gaps
    closed), i.e. the width of the widest part of the footprint, robust for bent or branching runs (an L-shaped
    pipe run is as thin as a straight one). length = 1st..99th percentile extent along the main xy axis."""
    from scipy import ndimage

    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 3:
        return float("inf"), 0.0
    ij = np.floor((xy - xy.min(axis=0)) / cell).astype(np.int64) + 2
    image = np.zeros(tuple(ij.max(axis=0) + 3), dtype=bool)
    image[ij[:, 0], ij[:, 1]] = True
    image = ndimage.binary_closing(image)
    distance = ndimage.distance_transform_edt(image) * cell
    thickness = 2.0 * float(np.percentile(distance[image], 95))
    centred = xy - xy.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(centred.T))
    along = centred @ vectors[:, -1]
    return thickness, float(np.percentile(along, 99) - np.percentile(along, 1))


def _linear_runs(ctx: Context, cls: np.ndarray, cand: np.ndarray, p: dict) -> tuple[np.ndarray, dict]:
    """Ceiling candidates of the linear service classes (``ceiling_linear_classes``: pipe, beam, cable) that belong
    to a linear run: real pipes, conduits and beams on or flush with the ceiling keep their class.

    A run is a 26-connected component of the class's points above ceil - ``linear_depth_m`` whose footprint is at
    most ``linear_max_width_m`` thick, at least ``linear_min_length_m`` long and ``linear_min_elongation`` times
    longer than thick (:func:`strip_shape`). Broad patches of these classes on the ceiling (label smear) stay
    candidates. The normal and the offset from the ceiling plane do not separate the two on flush runs (their
    points lie within the ceiling's noise band), the footprint shape does."""
    keep = np.zeros(ctx.N, dtype=bool)
    info: dict = {"components": 0, "linear": 0, "kept_points": 0, "kept_by_class": {}, "relabelled_by_class": {}}
    names = p.get("ceiling_linear_classes") or []
    if not names or not cand.any():
        return keep, info
    z = ctx.xyz[:, 2]
    low = ctx.ceil_z - float(p["linear_depth_m"])
    cell = float(p["linear_cell_m"])
    voxel = float(ctx.settings["voxel_m"])
    for k in ctx.cids(names):
        hit = cand & (cls == k)
        if not hit.any():
            continue
        sel = np.flatnonzero((cls == k) & (z >= low))
        comp, size = voxel_components(ctx.xyz[sel], voxel)
        order = np.argsort(comp, kind="stable")
        bounds = np.searchsorted(comp[order], np.arange(len(size) + 1))
        for c in np.unique(comp[hit[sel]]):
            members = sel[order[bounds[c]:bounds[c + 1]]]
            info["components"] += 1
            thickness, length = strip_shape(ctx.xyz[members, :2], cell)
            if thickness <= float(p["linear_max_width_m"]) and length >= float(p["linear_min_length_m"])                     and length >= float(p["linear_min_elongation"]) * thickness:
                keep[members] = True
                info["linear"] += 1
        kept = int((keep & hit).sum())
        if kept:
            info["kept_by_class"][ctx.name(k)] = kept
        if int(hit.sum()) - kept:
            info["relabelled_by_class"][ctx.name(k)] = int(hit.sum()) - kept
    keep &= cand
    info["kept_points"] = int(keep.sum())
    return keep, info


def _face_columns(ctx: Context, cls: np.ndarray, cand: np.ndarray, beyond: np.ndarray, p: dict,
                  margin_m: float = 0.0, face_ids: list[int] | None = None) -> tuple[np.ndarray, dict]:
    """Level candidates that are the end of a vertical face of their own class (CAD regression round 4).

    The PCA normal of a wall point within a few centimetres of the floor or the ceiling is dominated by the level
    surface (the 3x3x3 voxel neighbourhood holds more floor / ceiling than wall), so the top and the bottom band of
    every wall, lintel and door face look horizontal. A candidate is such a face end when its own class continues
    away from the level in the same ``face_cell_m`` xy column: at least ``face_min_points`` points of the class in
    ``beyond`` (the band ``face_reach_m`` past the level tolerance), or within ``margin_m`` of such a column (the
    strip in front of a face that the plan reads as the face's foot / top). A real level patch with a wrong label has no
    face of its class above (floor) or below (ceiling) it and is still relabelled. The plan builder needs those face
    ends (wall height bins, floor contact, soffits); without them rooms merge in the DXF / IFC.
    With ``face_ids`` the face may be of any of these classes (object footprints in front of a wall or door).
    Returns (protected candidates, stats)."""
    protected = np.zeros(ctx.N, dtype=bool)
    info = {"protected": 0, "protected_by_class": {}}
    if not cand.any() or float(p.get("face_reach_m") or 0.0) <= 0.0:
        return protected, info
    cell = float(p["face_cell_m"])
    xy = ctx.xyz[:, :2]
    origin = xy.min(axis=0) - cell
    cx = np.floor((xy[:, 0] - origin[0]) / cell).astype(np.int64)
    cy = np.floor((xy[:, 1] - origin[1]) / cell).astype(np.int64)
    reach = int(np.ceil(max(float(margin_m), 0.0) / cell - 1e-9))
    width = int(cy.max()) + 3 + 2 * reach
    key = (cx + reach) * width + (cy + reach)
    offsets = [dx * width + dy for dx in range(-reach, reach + 1) for dy in range(-reach, reach + 1)
               if (dx * dx + dy * dy) * cell * cell <= margin_m * margin_m + 1e-12]
    groups = [(None, cand, beyond & np.isin(cls, face_ids))] if face_ids is not None else         [(k, cand & (cls == k), beyond & (cls == k)) for k in np.unique(cls[cand])]
    for k, chosen, body in groups:
        sel = np.flatnonzero(chosen)
        if not body.any() or not len(sel):
            continue
        body_keys, body_counts = np.unique(key[body], return_counts=True)
        face_keys = body_keys[body_counts >= int(p["face_min_points"])]
        near = np.zeros(len(sel), dtype=bool)
        for offset in offsets:
            near |= lookup(face_keys, key[sel] + offset) >= 0
        hit = sel[near]
        protected[hit] = True
        for name, count in ctx.counts(cls, np.isin(np.arange(ctx.N), hit), 10).items() if len(hit) else ():
            info["protected_by_class"][name] = info["protected_by_class"].get(name, 0) + count
    info["protected"] = int(protected.sum())
    return protected, info


def _object_footprints(ctx: Context, cls: np.ndarray, p: dict) -> tuple[np.ndarray, dict]:
    """F1: horizontal object-class points at floor level -> floor, unless the object has a body above them
    (>= body_min_points points of the same class at body_low..body_high m in the same xy cell)."""
    xyz, h = ctx.xyz, ctx.h
    classes = ctx.cids(p["object_classes"])
    cand = np.isin(cls, classes) & ctx.horiz & (np.abs(h) < float(p["object_tolerance_m"]))
    cell = float(p["object_cell_m"])
    origin = xyz[:, :2].min(axis=0) - cell
    cx = np.floor((xyz[:, 0] - origin[0]) / cell).astype(np.int64)
    cy = np.floor((xyz[:, 1] - origin[1]) / cell).astype(np.int64)
    width = int(cy.max()) + 3
    key = cx * width + cy
    protected = np.zeros(ctx.N, dtype=bool)
    for k in classes:
        body = (cls == k) & (h >= float(p["body_low_m"])) & (h <= float(p["body_high_m"]))
        sel = cand & (cls == k)
        if not body.any() or not sel.any():
            continue
        body_keys, body_counts = np.unique(key[body], return_counts=True)
        position = lookup(body_keys, key[sel])
        support = np.where(position >= 0, body_counts[np.maximum(position, 0)], 0)
        protected[np.flatnonzero(sel)[support >= int(p["body_min_points"])]] = True
    flip = cand & ~protected
    return flip, {"candidates": int(cand.sum()), "body_protected": int((cand & protected).sum())}


def _tray_patches(ctx: Context, cls: np.ndarray, p: dict) -> tuple[np.ndarray, dict]:
    """Flush shower trays: large horizontal sanitary patches at floor level that lie in a sanitary instance's
    xy box (+pad) or are clearly brighter than the surrounding floor stay sanitary."""
    from scipy.spatial import cKDTree

    sanitary, floor = ctx.cid("sanitary fixtures"), ctx.cid("floor")
    xyz, h = ctx.xyz, ctx.h
    patch = np.zeros(ctx.N, dtype=bool)
    idx = np.flatnonzero((cls == sanitary) & (np.abs(h) < float(p["tray_height_m"])) & (ctx.nz > float(p["level_normal_z"])))
    info = {"components": 0, "large": 0, "instance": 0, "brightness": 0, "points": 0}
    if not len(idx):
        return patch, info
    comp, size = voxel_components(xyz[idx], float(ctx.settings["voxel_m"]))
    n = len(size)
    info["components"] = n
    cell = float(p["tray_cell_m"])
    cx = np.floor(xyz[idx, 0] / cell).astype(np.int64)
    cy = np.floor(xyz[idx, 1] / cell).astype(np.int64)
    pairs = np.unique(np.stack([comp, cx, cy], axis=1), axis=0)
    cells = np.bincount(pairs[:, 0], minlength=n)
    large = cells * cell * cell >= float(p["tray_area_m2"])
    info["large"] = int(large.sum())
    triggers = set(p["tray_triggers"])
    trigger = np.zeros(n, dtype=bool)
    if "instance" in triggers:
        inbox = np.zeros(len(idx), dtype=bool)
        for inst in ctx.instances:
            if inst.get("class_name") == "sanitary fixtures":
                inbox |= in_box_xy(xyz[idx], inst["bbox_min"], inst["bbox_max"], float(p["tray_pad_m"]))
        share = np.bincount(comp, weights=inbox, minlength=n) / np.maximum(size, 1)
        hit = large & (share > float(p["tray_instance_share"]))
        info["instance"] = int(hit.sum())
        trigger |= hit
    if "brightness" in triggers and ctx.rgb is not None and large.any():
        brightness = ctx.rgb.astype(np.float32).mean(axis=1)
        floor_idx = np.flatnonzero((cls == floor) & (np.abs(h) <= float(p["floor_band_m"])))[::int(p["tray_floor_subsample"])]
        if len(floor_idx):
            tree = cKDTree(xyz[floor_idx, :2].astype(np.float64))
            order = np.argsort(comp, kind="stable")
            bounds = np.searchsorted(comp[order], np.arange(n + 1))
            hit = np.zeros(n, dtype=bool)
            for c in np.flatnonzero(large):
                members = idx[order[bounds[c]:bounds[c + 1]]]
                near = tree.query_ball_point(xyz[members, :2].mean(axis=0), float(p["tray_floor_radius_m"]))
                if len(near) >= int(p["tray_floor_min_points"]):
                    ratio = brightness[members].mean() / max(float(np.median(brightness[floor_idx[near]])), 1.0)
                    hit[c] = ratio >= float(p["tray_brightness"])
            info["brightness"] = int(hit.sum())
            trigger |= hit
    patch[idx[trigger[comp]]] = True
    info["points"] = int(patch.sum())
    return patch, info


def run_levels(ctx: Context, p: dict) -> StepResult:
    """L1: the single floor/ceiling level rule.

    ceiling: horizontal (nz > level_normal_z) points of ``ceiling_classes`` within ceiling_tolerance_m of the
    ceiling level (not more than ceiling_protect_below_m below it, not within ceiling_body_distance_m of a
    ceiling-mounted body, not part of a linear run of a ``ceiling_linear_classes`` class, see
    :func:`_linear_runs`, not the top of a vertical face of their class, see :func:`_face_columns`) -> ceiling.
    floor (structural): horizontal ``floor_classes`` within floor_tolerance_m of the (dominant) floor level or of a
    further real floor level (:func:`secondary_floor_levels`), not the foot of a vertical face of their class
    -> floor. floor
    (objects, F1): see :func:`_object_footprints`, minus shower trays. A floor candidate more than seethrough_margin_m beyond its nearest wall plane (room side = floor majority) lies outside
    the room (seen through glass) -> unknown.
    """
    from scipy.spatial import cKDTree

    xyz, h, cls = ctx.xyz, ctx.h, ctx.labels
    z = xyz[:, 2]
    labels = cls.copy()
    level_nz = float(p["level_normal_z"])
    stats: dict = {}
    ceiling = np.float32(ctx.ceil_z)
    cand = np.isin(cls, ctx.cids(p["ceiling_classes"])) & (ctx.nz > level_nz) \
        & (np.abs(z - ceiling) <= float(p["ceiling_tolerance_m"])) & (z > ceiling - float(p["ceiling_protect_below_m"]))
    body = np.isin(cls, ctx.cids(p["ceiling_body_classes"]))
    if body.any() and cand.any():
        tree = cKDTree(xyz[body].astype(np.float64))
        near, _ = tree.query(xyz[cand].astype(np.float64), k=1, distance_upper_bound=float(p["ceiling_body_distance_m"]),
                             workers=-1)
        cand[np.flatnonzero(cand)[np.isfinite(near)]] = False
    runs, stats["linear_runs"] = _linear_runs(ctx, cls, cand, p)
    cand &= ~runs
    reach = float(p.get("face_reach_m") or 0.0)
    below = (z < ceiling - float(p["ceiling_tolerance_m"])) & (z >= ceiling - float(p["ceiling_tolerance_m"]) - reach)
    faces, stats["ceiling_faces"] = _face_columns(ctx, cls, cand, below, p, float(p.get("ceiling_face_margin_m") or 0.0))
    cand &= ~faces
    labels[cand] = ctx.cid("ceiling")
    stats["to_ceiling"] = int(cand.sum())
    stats["to_ceiling_by_class"] = ctx.counts(cls, cand, 10)
    tolerance = float(p["floor_tolerance_m"])
    at_floor = np.abs(h) <= tolerance
    extra = secondary_floor_levels(ctx.levels, float(p["floor_secondary_min_share"]), tolerance)
    for level in extra:
        at_floor |= np.abs(z - np.float32(level)) <= tolerance
    stats["floor_z"], stats["floor_levels_extra"] = round(ctx.floor_z, 4), [round(level, 4) for level in extra]
    structural = np.isin(cls, ctx.cids(p["floor_classes"])) & (ctx.nz > level_nz) & at_floor & (labels == cls)
    faces = np.zeros(ctx.N, dtype=bool)
    stats["floor_faces"] = {"protected": 0, "protected_by_class": {}}
    for level in [ctx.floor_z, *extra]:  # per floor level: its own band, never another level's patch
        offset = z - np.float32(level)
        at_level = structural & (np.abs(offset) <= tolerance)
        above = (offset > tolerance) & (offset <= tolerance + reach) & ~at_floor
        hit, info = _face_columns(ctx, cls, at_level, above, p, float(p.get("floor_face_margin_m") or 0.0))
        faces |= hit
        for name, count in info["protected_by_class"].items():
            stats["floor_faces"]["protected_by_class"][name] = stats["floor_faces"]["protected_by_class"].get(name, 0) + count
    stats["floor_faces"]["protected"] = int(faces.sum())
    structural &= ~faces
    objects, f1 = _object_footprints(ctx, cls, p)
    stats["object_candidates"], stats["object_body_protected"] = f1["candidates"], f1["body_protected"]
    margin = float(p.get("object_face_margin_m") or 0.0)
    if margin > 0.0 and objects.any():  # clutter in front of a wall / door foot: the plan reads it as not walkable
        above = (h > tolerance) & (h <= tolerance + reach)
        near, stats["object_faces"] = _face_columns(ctx, cls, objects, above, p, margin, ctx.cids(p["floor_classes"]))
        objects &= ~near
    if p["tray_guard"]:
        patch, info = _tray_patches(ctx, cls, p)
        stats["tray"] = info
        stats["tray_exempted"] = int((objects & patch).sum())
        objects &= ~patch
    if p["seethrough"] and (structural | objects).any() and ctx.walls:
        idx = np.flatnonzero(structural | objects)
        signs, shares = ctx.interior_signs(cls, float(p["seethrough_radius_m"]), float(p["floor_band_m"]))
        valid = (signs != 0) & (shares >= float(p["seethrough_share"]))
        signed, distance, usable = ctx.nearest_plane_side(idx, signs, valid, float(p["seethrough_extent_margin_m"]))
        outside = usable & (signed < 0) & (distance > float(p["seethrough_margin_m"]))
        far = np.zeros(ctx.N, dtype=bool)
        far[idx[outside]] = True
        labels[far] = ctx.cid("unknown")
        structural &= ~far
        objects &= ~far
        stats["seethrough_unknown"] = int(far.sum())
        stats["seethrough_by_class"] = ctx.counts(cls, far, 8)
    floor = ctx.cid("floor")
    labels[structural] = floor
    labels[objects] = floor
    stats["floor_structural"] = ctx.counts(cls, structural, 8)
    stats["floor_objects"] = ctx.counts(cls, objects, 8)
    return StepResult(labels=labels, stats=stats)


def run_ceiling_wall_plane(ctx: Context, p: dict) -> StepResult:
    """U1c: vertical ceiling points on a wall plane (dwall <= wall_plane_m), more than level_guard_m away from the
    ceiling level -> wall."""
    cls = ctx.labels
    hit = (cls == ctx.cid("ceiling")) & ctx.vert & (ctx.dwall <= float(p["wall_plane_m"])) \
        & (np.abs(ctx.xyz[:, 2] - ctx.ceil_z) > float(p["level_guard_m"]))
    labels = cls.copy()
    labels[hit] = ctx.cid("wall")
    return StepResult(labels=labels, stats={"ceiling_to_wall": int(hit.sum())})
