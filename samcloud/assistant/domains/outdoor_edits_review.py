# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Edit operations of the outdoor (drone site) model the automatic AI review needs on top of ``outdoor_edits``.

* ``merge_curbs`` / ``merge_fences``: two pieces of one curb / fence line (overlapping, or end to end with a small gap)
  become one element; the part of the other piece that lies on the target is dropped, the rest is appended;
* ``set_fence_base``: the height reference of a fence that does not stand on the terrain -- a railing on a flat roof, a
  balcony or a retaining wall: its bottom edge is set to an absolute LN02 height (the fence keeps its height), and it
  can be marked as a railing;
* ``convert_tree_to_shrub``: a "tree" that is really a low bush / hedge piece becomes a shrub (outline = the crown
  circle, same base and height).

They are merged into :data:`samcloud.assistant.domains.outdoor_edits.OPS` (tool tier "full"), go through the same
proposal, QA and edit history and replay deterministically (the other piece is found again by its signature, a
converted element is stored with the op).  Coordinates are LV95 e / n metres, heights LN02 metres.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from samcloud.assistant.edits import Change, EditError, EditOp

MERGE_DEFAULT_GAP_M = 1.0
MERGE_MAX_GAP_M = 5.0
MERGE_OVERLAP_SIDE_M = 0.6  # a vertex of the other piece this close to the target line lies "on" it
SHRUB_MAX_HEIGHT_M = 6.0
SHRUB_CIRCLE_POINTS = 16
RAILING_NAME = "Geländer"


def _resolve_other(ctx: Any, op: EditOp, kind: str) -> Any:
    from samcloud.assistant.domains import outdoor_edits as oe

    other_id = str(op.params.get("other") or "").strip()
    if not other_id:
        raise EditError("other (the id of the second piece) is missing.", key=oe.BAD_PARAMS_KEY, params={"param": "other"})
    stored = op.params.get("_other")
    if ctx.replay and isinstance(stored, dict):
        resolved = oe.resolve_signature(ctx.scene, stored, preferred_id=other_id, strict=True)
        if resolved is None:
            raise EditError(f"Element {other_id} of this edit is no longer in the model.", key=oe.NOT_FOUND_KEY,
                            params={"id": other_id})
        other_id = resolved
    other = ctx.get(other_id, kind)
    signature = oe.signature_of(ctx.scene, other.id)
    if signature is not None:
        ctx.resolved["_other"] = signature
    ctx.resolved["other"] = other.id
    return other


def _merged_order(target_xy: np.ndarray, other_xy: np.ndarray, max_gap: float) -> tuple[list[int], list[int], float]:
    """Indices of the other piece's vertices that go before the target's start and after its end (in axis order), and
    the join gap; vertices that lie on the target line are dropped."""
    from shapely.geometry import LineString, Point

    line = LineString(target_xy)
    before: list[tuple[float, int]] = []
    after: list[tuple[float, int]] = []
    gap = math.inf
    for index, (x, y) in enumerate(other_xy):
        point = Point(float(x), float(y))
        station = float(line.project(point))
        distance = float(line.distance(point))
        if 1e-6 < station < line.length - 1e-6 and distance <= MERGE_OVERLAP_SIDE_M:
            gap = 0.0  # overlapping pieces
            continue
        if station <= 1e-6:
            d = float(np.hypot(x - target_xy[0, 0], y - target_xy[0, 1]))
            before.append((d, index))
        else:
            d = float(np.hypot(x - target_xy[-1, 0], y - target_xy[-1, 1]))
            after.append((d, index))
        gap = min(gap, d)
    if gap > max_gap:
        raise EditError(f"The pieces are {gap:.2f} m apart (max {max_gap:.2f} m; give max_gap_m up to {MERGE_MAX_GAP_M} m).",
                        key="assistant.edit.not_adjacent", params={"id": "", "other": ""})
    return ([index for _d, index in sorted(before, reverse=True)], [index for _d, index in sorted(after)],
            0.0 if not math.isfinite(gap) else gap)


def _op_merge_lines(kind: str) -> Any:
    def handler(ctx: Any, op: EditOp) -> list[Change]:
        from samcloud.assistant.domains import outdoor_edits as oe

        target = ctx.get(op.target, kind)
        other = _resolve_other(ctx, op, kind)
        if other.id == target.id:
            raise EditError("An element cannot be merged with itself.", key=oe.BAD_PARAMS_KEY, params={"param": "other"})
        max_gap = oe._number(op.params, "max_gap_m")
        max_gap = MERGE_DEFAULT_GAP_M if max_gap is None else float(min(max(max_gap, 0.0), MERGE_MAX_GAP_M))
        a = np.asarray(target.params.axis, dtype=np.float64)
        b = np.asarray(other.params.axis, dtype=np.float64)
        before, after, gap = _merged_order(a[:, :2], b[:, :2], max_gap)
        axis = np.vstack([b[before], a, b[after]]) if before or after else a
        update: dict[str, Any] = {"axis": [tuple(map(float, row)) for row in axis]}
        if kind == "curb":
            fa, fb = target.params.foot_z, other.params.foot_z
            if fa is not None and len(fa) == len(a):
                fb_values = np.asarray(fb, dtype=np.float64) if fb is not None and len(fb) == len(b) \
                    else b[:, 2] - float(other.params.height)
                update["foot_z"] = [float(v) for v in [*fb_values[before], *np.asarray(fa, dtype=np.float64), *fb_values[after]]]
            update.update({"gutter_axis": None, "gutter_z_outer": None})
        else:
            ba = np.asarray(target.params.bottom_z, dtype=np.float64) if target.params.bottom_z is not None \
                and len(target.params.bottom_z) == len(a) else a[:, 2] - float(target.params.height)
            bb = np.asarray(other.params.bottom_z, dtype=np.float64) if other.params.bottom_z is not None \
                and len(other.params.bottom_z) == len(b) else b[:, 2] - float(other.params.height)
            update["bottom_z"] = [float(v) for v in [*bb[before], *ba, *bb[after]]]
        evidence = dict(target.evidence)
        evidence["length_m"] = oe._r(oe.polyline_length(axis[:, :2]))
        evidence["merged"] = [*list(evidence.get("merged") or []), other.id]
        merged = oe._replaced(target, update, "axis", evidence=evidence)
        before_target = oe.snapshot(ctx.scene, target)
        before_other = oe.snapshot(ctx.scene, other)
        ctx.drop(other.id)
        ctx.put(merged)
        ctx.notes.append(f"{other.id} merged into {target.id} (gap {gap:.2f} m, {len(before) + len(after)} vertices appended)")
        return [Change(target.id, kind, "modified", before_target, oe.snapshot(ctx.scene, merged), f"merged with {other.id}"),
                Change(other.id, kind, "removed", before_other, None, f"merged into {target.id}")]

    handler.__name__ = f"_op_merge_{kind}s"
    return handler


def _op_set_fence_base(ctx: Any, op: EditOp) -> list[Change]:
    from samcloud.assistant.domains import outdoor_edits as oe
    from samcloud.assistant.domains.outdoor_scene import origin_offset

    fence = ctx.get(op.target, "fence")
    base = oe._number(op.params, "base_z")
    railing = op.params.get("railing")
    if base is None and railing is None:
        raise EditError("set_fence_base needs base_z (LN02) and / or railing.", key=oe.BAD_PARAMS_KEY, params={"param": "base_z"})
    p = fence.params
    axis = np.asarray(p.axis, dtype=np.float64)
    update: dict[str, Any] = {}
    names: list[str] = []
    evidence = dict(fence.evidence)
    fields: dict[str, Any] = {}
    if base is not None:
        local = float(base) - float(origin_offset(ctx.scene)[2])
        ground = ctx.surface(axis[:, :2])
        reference = float(np.nanmedian(ground)) if np.isfinite(ground).any() else float(np.median(axis[:, 2]) - float(p.height))
        if not -5.0 <= local - reference <= 150.0:
            raise EditError(f"base_z {float(base):.2f} lies {local - reference:+.1f} m from the terrain: out of range.",
                            key=oe.INVALID_KEY, params={"name": "base_z", "value": float(base), "min": -5, "max": 150})
        update["bottom_z"] = [local] * len(axis)
        update["axis"] = [(float(x), float(y), local + float(p.height)) for x, y, _z in axis]
        names += ["axis"]
        evidence["base_reference"] = "roof" if local - reference > 1.5 else "manual"
        evidence["base_above_terrain_m"] = oe._r(local - reference, 2)
    if railing is not None:
        evidence["railing"] = bool(railing)
        if bool(railing) and RAILING_NAME.lower() not in str(fence.name or "").lower():
            fields["name"] = f"{RAILING_NAME} {str(fence.id).rsplit('-', 1)[-1][:6]}"
    changed = oe._replaced(fence, update, *names, evidence=evidence, **fields)
    ctx.put(changed)
    before, after = oe.snapshot(ctx.scene, fence), oe.snapshot(ctx.scene, changed)
    offset_z = float(origin_offset(ctx.scene)[2])
    before["base_ln02"] = oe._r(float(np.median(axis[:, 2])) - float(p.height) + offset_z if p.bottom_z is None
                                else float(np.median(np.asarray(p.bottom_z, dtype=np.float64))) + offset_z)
    after["base_ln02"] = oe._r(float(np.median(np.asarray(changed.params.bottom_z, dtype=np.float64))) + offset_z) \
        if changed.params.bottom_z is not None else before["base_ln02"]
    if railing is not None:
        after["railing"] = bool(railing)
    return [Change(fence.id, "fence", "modified", before, after, "height reference changed")]


def _op_convert_tree_to_shrub(ctx: Any, op: EditOp) -> list[Change]:
    from samcloud.assistant.domains import outdoor_edits as oe
    from samcloud.bim.core.model import ParamOrigin, ShrubElement, ShrubParams, Status

    tree = ctx.get(op.target, "tree")
    stored = op.params.get("_element")
    if ctx.replay and isinstance(stored, dict):
        shrub = ShrubElement.model_validate(copy.deepcopy(stored))
    else:
        p = tree.params
        height = float(p.height)
        if height > SHRUB_MAX_HEIGHT_M:
            raise EditError(f"{tree.id} is {height:.1f} m high: too high for a shrub (max {SHRUB_MAX_HEIGHT_M} m).",
                            key=oe.INVALID_KEY, params={"name": "height", "value": round(height, 2), "min": 0,
                                                        "max": SHRUB_MAX_HEIGHT_M})
        radius = max(0.25, float(p.crown_diameter) / 2.0)
        cx, cy = float(p.trunk_xy[0]), float(p.trunk_xy[1])
        if p.crown_offset is not None:
            cx, cy = cx + float(p.crown_offset[0]), cy + float(p.crown_offset[1])
        angles = np.linspace(0.0, 2.0 * math.pi, SHRUB_CIRCLE_POINTS, endpoint=False)
        outline = [(cx + radius * math.cos(angle), cy + radius * math.sin(angle)) for angle in angles]
        shrub = ShrubElement(id=oe._new_id("shrub"), name=f"Strauch {str(tree.id).rsplit('-', 1)[-1][:6]}",
                             params=ShrubParams(outline=outline, base_z=float(p.base_z), height=height),
                             param_origin={"outline": ParamOrigin.MEASURED, "height": ParamOrigin.MEASURED}, status=Status.OK,
                             evidence={"added": "assistant", "converted_from": tree.id, "converted_kind": "tree"},
                             notes=[f"converted from tree {tree.id} by the AI assistant"], **oe._manual_fields(False))
        if getattr(tree, "site_id", None) is not None:
            shrub.site_id = tree.site_id
        ctx.resolved["_element"] = shrub.model_dump(mode="json")
    before = oe.snapshot(ctx.scene, tree)
    ctx.drop(tree.id)
    ctx.add(shrub)
    return [Change(tree.id, "tree", "removed", before, None, f"converted to shrub {shrub.id}"),
            Change(shrub.id, "shrub", "added", None, oe.snapshot(ctx.scene, shrub), f"shrub from tree {tree.id}")]


def review_specs() -> list[Any]:
    """The :class:`~samcloud.assistant.domains.outdoor_edits.OutdoorOpSpec` entries of the review ops (tier "full")."""
    from samcloud.assistant.domains import outdoor_edits as oe

    other = {"type": "string", "description": "Id or label of the second piece (it is removed)."}
    gap = oe._n(f"Largest gap between the pieces in metres (default {MERGE_DEFAULT_GAP_M}, max {MERGE_MAX_GAP_M}).")
    return [
        oe._spec("merge_curbs", "curb", oe.TIER_FULL, _op_merge_lines("curb"),
                 "Merge two pieces of one curb line (overlapping duplicates, or end to end) into the target; the other "
                 "piece is removed. For a pure duplicate that adds no length, delete_curb is enough.",
                 {"other": other, "max_gap_m": gap}, ("other",)),
        oe._spec("merge_fences", "fence", oe.TIER_FULL, _op_merge_lines("fence"),
                 "Merge two pieces of one fence line (overlapping duplicates, or end to end) into the target; the other "
                 "piece is removed.", {"other": other, "max_gap_m": gap}, ("other",)),
        oe._spec("set_fence_base", "fence", oe.TIER_FULL, _op_set_fence_base,
                 "Height reference of a fence that does not stand on the terrain (railing on a flat roof, balcony, "
                 "retaining wall): base_z = absolute LN02 height of its bottom edge (the fence keeps its height); "
                 "railing=true marks it as a railing.",
                 {"base_z": oe._n("Absolute LN02 height of the bottom edge in metres."),
                  "railing": {"type": "boolean", "description": "True = this is a railing (roof / balcony), not a site fence."}}),
        oe._spec("convert_tree_to_shrub", "tree", oe.TIER_FULL, _op_convert_tree_to_shrub,
                 "Replace a 'tree' that is really a low bush / hedge piece (no trunk, lower than about 3 m, wider than "
                 "high) by a shrub with the crown's outline, base and height."),
        *_dossier_specs(),
    ]


def _dossier_specs() -> list[Any]:
    from samcloud.assistant.domains.outdoor_edits_ops import dossier_specs

    return dossier_specs()


__all__ = ["review_specs"]
