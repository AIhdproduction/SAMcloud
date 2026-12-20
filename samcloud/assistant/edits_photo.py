# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Edit operations that rest on photo evidence (indoor plan, tool tier "full").

* ``fit_furniture_from_photos``: a furniture item (new, or ``target`` = an existing item that looks wrong) from the
  multi-view masks of :func:`samcloud.assistant.photo_evidence.measure_object`: an oriented box standing on the floor
  (hanging kinds keep their measured bottom), shaped by :mod:`samcloud.bim.furniture_recon` from the hull points when it
  can; the box stays when the reconstruction fails.
* ``refit_wall_from_photos``: one wall moved along its normal by the photo-edge consensus
  (:func:`samcloud.assistant.photo_evidence.wall_offset_evidence`, the rows of the bounded photo fit).  Limits as in
  :mod:`samcloud.bim.photo_fit`: dense cloud -> at most ``PhotoFitSettings.max_shift_m``, thin cloud -> at most
  :data:`samcloud.assistant.photo_evidence.MAX_WALL_SHIFT_M`; the window coverage (window-class points covered by the
  window openings, :func:`samcloud.bim.photo_fit.window_point_coverage`) must not drop.
* ``add_opening`` with ``evidence_id`` uses :func:`opening_params_from_photos`.

Every op needs ``evidence_id`` from the read tool ``photo_evidence`` (the model never passes numbers); the measurement is
stored with the op (``_evidence`` / ``_item``) so a replay after a recompute needs no photos.  Point evidence first: a
photo measurement replaces it only where the cloud is thin (:func:`samcloud.assistant.evidence.decide_evidence`).  The
ops go through the same :class:`~samcloud.assistant.edits.Proposal`, QA gate, score guard and edit history (undo) as
every other edit.  Applied changes carry ``evidence: photo``.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

import numpy as np

from samcloud.assistant import photo_evidence
from samcloud.assistant.edits import (
    Change,
    EditError,
    EditOp,
    OpSpec,
    _Context,
    _next_furniture_id,
    _require,
    _schema,
    snapshot,
)
from samcloud.assistant.evidence import FURNITURE_KINDS, FurnitureKind, decide_evidence, photo_box, resolve_kind

LOGGER = logging.getLogger(__name__)

PHOTO_EVIDENCE = "photo"
PHOTO_OP_NAMES = ("fit_furniture_from_photos", "refit_wall_from_photos")
OPENING_KINDS = ("door", "window", "passage")
_EVIDENCE_ID = {"type": "string", "description": "photo_evidence id"}
_TARGET = {"type": "string", "description": "Plan id of the element (e.g. W003, F007)."}


# ------------------------------------------------------------------------------------------------------- evidence
def resolve_photo_evidence(op: EditOp, kinds: tuple[str, ...] | None = None) -> dict[str, Any]:
    """The photo measurement of an op: the stored one on a replay (``_evidence``), else the registered ``evidence_id``.

    Raises :class:`EditError` for a missing / unknown id, a measurement that is not enough or of another kind."""
    stored = op.params.get("_evidence")
    if isinstance(stored, dict):
        return copy.deepcopy(stored)
    identifier = str(op.params.get("evidence_id") or "").strip()
    if not identifier:
        raise EditError(f"{op.op} needs evidence_id from the photo_evidence tool.",
                        key="assistant.edit.photo_evidence_missing", params={"id": "-"})
    evidence = photo_evidence.lookup(identifier)
    if evidence is None:
        raise EditError(f"There is no photo measurement {identifier}: call photo_evidence first.",
                        key="assistant.edit.photo_evidence_missing", params={"id": identifier})
    kind = str(evidence.get("kind") or "")
    if kinds is not None and kind not in kinds:
        raise EditError(f"Photo measurement {identifier} is a {kind}, not a {' / '.join(kinds)}.",
                        key="assistant.edit.bad_params", params={"param": "evidence_id"})
    if not evidence.get("ok"):
        reason = str(evidence.get("reason") or "not consistent in two views")
        raise EditError(f"Photo measurement {identifier} is no evidence: {reason}.", key="assistant.edit.no_evidence",
                        params={"kind": kind, "points": 0, "reason": reason})
    return evidence


def _stored(evidence: dict[str, Any]) -> dict[str, Any]:
    return photo_evidence.compact(evidence)


# ------------------------------------------------------------------------------------------------------ furniture
def photo_item(ctx: _Context, spec: FurnitureKind, evidence: dict[str, Any]) -> Any:
    """A :class:`~samcloud.bim.plan_model.PlanFurniture` from a photo measurement (plan metres -> plan units)."""
    from samcloud.bim.plan_model import PlanFurniture

    plan, upm = ctx.plan, ctx.upm
    ring = evidence.get("footprint_m") or []
    if len(ring) < 3:
        raise EditError("The photo measurement has no footprint.", key="assistant.edit.no_evidence",
                        params={"kind": spec.key, "points": 0, "reason": "no footprint"})
    z_m = list(evidence.get("z_m") or [0.0, spec.size_m[2]])
    hanging = spec.default_z_m is not None
    bottom = float(z_m[0]) if hanging else 0.0
    top = max(float(z_m[1]), bottom + 0.05)
    floor = float(plan.floor_z)
    footprint = [[float(x) * upm, float(y) * upm] for x, y in ring]
    item = PlanFurniture(
        id=_next_furniture_id(plan), instance_id=None, label=spec.label, semantic_label=spec.semantic_label,
        catalogue_kind=spec.catalogue_kind, layer=spec.layer, footprint=footprint,
        z_min=floor + bottom * upm, z_max=floor + top * upm, z_source="assistant", default_height_m=round(top, 3),
        mounting="wall" if hanging else None, floor_contact=None if hanging else True,
    )
    points = np.asarray(evidence.get("points_m") or [], dtype=float).reshape(-1, 3)
    if len(points):
        try:  # furniture_recon: parametric family shape from the hull points (box kept on failure)
            from samcloud.bim.furniture_recon.cloud import SceneCloud
            from samcloud.bim.furniture_recon.pipeline import reconstruct_items

            local = np.column_stack((points[:, 0] * upm, points[:, 1] * upm, floor + points[:, 2] * upm))
            cloud = SceneCloud(local, np.zeros(len(local), np.int32), np.zeros(len(local), np.int64), [])
            reconstruct_items([item], cloud, units_per_metre=upm, floor_z=floor, ceiling_z=plan.ceiling_z)
        except Exception as error:  # noqa: BLE001 - the measured box stays
            LOGGER.info("assistant: photo furniture reconstruction failed (%s), box kept", type(error).__name__)
            ctx.notes.append(f"shape reconstruction failed ({type(error).__name__}): photo box kept")
    # the photo measurement decides footprint and heights (the hull is coarser than scan points)
    item.footprint = footprint
    item.z_min = floor + bottom * upm
    item.z_max = floor + top * upm
    fit = dict(item.fit or {})
    fit.update({"added": "assistant", "evidence": PHOTO_EVIDENCE, "photo_views": len(evidence.get("views") or []),
                "photo_evidence": str(evidence.get("id") or "")})
    item.fit = fit
    return item


def _op_fit_furniture_from_photos(ctx: _Context, op: EditOp) -> list[Change]:
    from samcloud.bim.plan_model import PlanFurniture

    plan = ctx.plan
    existing = _require(plan, op.target, "furniture") if op.target else None
    stored = op.params.get("_item")
    if isinstance(stored, dict):  # replay: the item as measured when the edit was accepted
        item = PlanFurniture.from_dict({**copy.deepcopy(stored), "id": _next_furniture_id(plan)})
        evidence = op.params.get("_evidence") if isinstance(op.params.get("_evidence"), dict) else {}
    else:
        evidence = resolve_photo_evidence(op, tuple(FURNITURE_KINDS))
        kind = op.params.get("kind") or evidence.get("kind")
        spec = resolve_kind(kind)
        if spec is None:
            raise EditError(f"Unknown furniture kind {kind!r}.", key="assistant.edit.unknown_kind",
                            params={"kind": kind, "known": ", ".join(sorted(FURNITURE_KINDS))})
        measured = resolve_kind(evidence.get("kind"))
        if measured is None or not set(measured.classes) & set(spec.classes):
            raise EditError(f"Photo measurement {evidence.get('id')} shows a {evidence.get('kind')}, not a {spec.key}.",
                            key="assistant.edit.bad_params", params={"param": "evidence_id"})
        decision = decide_evidence(ctx.cloud, photo_box(evidence), spec.key, photo=evidence)
        if not decision.ok:
            raise EditError(decision.reason, key=decision.key, params=dict(decision.params))
        item = photo_item(ctx, spec, evidence)
        if decision.source == "points":
            ctx.notes.append(f"{spec.label}: the point cloud confirms it too ({decision.reason})")
        ctx.resolved["_item"] = {key: value for key, value in item.to_dict().items() if key != "id"}
        ctx.resolved["_evidence"] = _stored(evidence)
    views = len((evidence or {}).get("views") or [])
    note = f"evidence: photo ({views} views)"
    if existing is not None:
        before = snapshot(plan, "furniture", existing)
        replaced = PlanFurniture.from_dict({**item.to_dict(), "id": existing.id, "instance_id": existing.instance_id})
        plan.furniture[plan.furniture.index(existing)] = replaced
        return [Change(existing.id, "furniture", "modified", before, snapshot(plan, "furniture", replaced), note)]
    plan.furniture.append(item)
    return [Change(item.id, "furniture", "added", None, snapshot(plan, "furniture", item), note)]


# -------------------------------------------------------------------------------------------------------- openings
def opening_params_from_photos(ctx: _Context, op: EditOp, wall: Any) -> dict[str, Any]:
    """Fill ``add_opening`` parameters from a photo measurement of an opening in ``wall`` (missing ones only) and decide
    whether the closed-wall point check applies (dense cloud) or is replaced by the photos (thin cloud).

    Returns the measurement; sets ``_checked`` when the cloud around the opening is thin."""
    from samcloud.assistant.cloud_quality import OPENING_JAMB_M, wall_quality

    evidence = resolve_photo_evidence(op, OPENING_KINDS)
    replay = isinstance(op.params.get("_evidence"), dict)
    if not replay and evidence.get("wall") not in (None, wall.id):
        raise EditError(f"Photo measurement {evidence.get('id')} belongs to wall {evidence.get('wall')}, not {wall.id}.",
                        key="assistant.edit.bad_params", params={"param": "evidence_id"})
    along = photo_evidence.opening_along_wall(ctx.plan, wall, evidence)
    if along is None:
        raise EditError("The photo measurement has no extent along the wall.", key="assistant.edit.no_evidence",
                        params={"kind": evidence.get("kind"), "points": 0, "reason": "no extent"})
    if op.params.get("position_m") is None and op.params.get("center") is None:
        op.params["position_m"] = along["position_m"]
    if op.params.get("width_m") is None:
        op.params["width_m"] = along["width_m"]
    kind = str(op.params.get("kind") or "").strip().lower()
    if kind == "window" and op.params.get("sill_m") is None:
        op.params["sill_m"] = along["sill_m"]
    if op.params.get("head_m") is None:
        op.params["head_m"] = along["head_m"]
    if not replay:
        thin = True
        if ctx.cloud is not None:
            half = float(along["width_m"]) / 2.0
            quality = wall_quality(ctx.cloud, ctx.plan, wall, start_m=float(along["position_m"]) - half - OPENING_JAMB_M,
                                   end_m=float(along["position_m"]) + half + OPENING_JAMB_M)
            thin = bool(quality.get("thin"))
        if thin:  # thin cloud: the photos replace the closed-wall point check
            op.params["_checked"] = True
            ctx.notes.append(f"{kind} in wall {wall.id}: photo evidence in {len(evidence.get('views') or [])} views "
                             "where the cloud is thin")
        ctx.resolved["_evidence"] = _stored(evidence)
    return evidence


# ----------------------------------------------------------------------------------------------------------- walls
def _photo_fit_limit() -> float:
    try:
        from samcloud.bim.photo_fit import PhotoFitSettings

        return float(PhotoFitSettings().max_shift_m)
    except Exception:  # noqa: BLE001 - the documented default of the bounded photo fit
        return 0.10


def _guard_tolerance() -> float:
    try:
        from samcloud.bim.photo_fit import PhotoFitSettings

        return float(PhotoFitSettings().opening_guard_tolerance)
    except Exception:  # noqa: BLE001
        return 0.0


def _op_refit_wall_from_photos(ctx: _Context, op: EditOp) -> list[Change]:
    from samcloud.assistant.cloud_quality import wall_quality
    from samcloud.assistant.edits import _op_move_wall

    plan = ctx.plan
    wall = _require(plan, op.target, "wall")
    evidence = resolve_photo_evidence(op, ("wall",))
    replay = isinstance(op.params.get("_evidence"), dict)
    if not replay and str(evidence.get("wall") or "") != wall.id:
        raise EditError(f"Photo measurement {evidence.get('id')} belongs to wall {evidence.get('wall')}, not {wall.id}.",
                        key="assistant.edit.bad_params", params={"param": "evidence_id"})
    offset = float(evidence.get("offset_m") or 0.0)
    limit = photo_evidence.MAX_WALL_SHIFT_M
    if not replay and ctx.cloud is not None and not wall_quality(ctx.cloud, plan, wall).get("thin"):
        limit = _photo_fit_limit()  # dense cloud: only the bounded photo-fit refinement
    if abs(offset) < photo_evidence.MIN_WALL_SHIFT_M:
        raise EditError(f"The photos confirm wall {wall.id} (shift {offset:+.3f} m): nothing to do.",
                        key="assistant.edit.invalid_value", params={"name": "offset", "value": round(offset, 3),
                                                                    "min": photo_evidence.MIN_WALL_SHIFT_M, "max": limit})
    if abs(offset) > limit + 1e-9:
        raise EditError(f"The photos ask for {offset:+.2f} m; a photo refit of wall {wall.id} may move it at most "
                        f"{limit:.2f} m here.", key="assistant.edit.invalid_value",
                        params={"name": "offset", "value": round(offset, 3), "min": photo_evidence.MIN_WALL_SHIFT_M,
                                "max": round(limit, 3)})
    before = photo_evidence.window_coverage(plan, ctx.cloud)
    changes = _op_move_wall(ctx, EditOp("move_wall", wall.id, {"offset_m": offset, "chain": False}))
    after = photo_evidence.window_coverage(ctx.plan, ctx.cloud)
    if after < before - _guard_tolerance() - 1e-9:
        raise EditError(f"Moving wall {wall.id} by {offset:+.2f} m would lower the window coverage ({before:.3f} -> "
                        f"{after:.3f}).", key="assistant.edit.photo_window_guard",
                        params={"id": wall.id, "before": round(before, 3), "after": round(after, 3)})
    if not replay:
        ctx.resolved["_evidence"] = _stored(evidence)
    views = int(evidence.get("views") or 0)
    for change in changes:
        if change.element_id == wall.id and change.after is not None:
            change.after = {**change.after, "evidence": PHOTO_EVIDENCE}
            change.note = f"evidence: photo ({views} views, {evidence.get('source', 'edges')}), {offset:+.3f} m"
    return changes


# ------------------------------------------------------------------------------------------------------- registry
PHOTO_OPS: dict[str, OpSpec] = {
    "fit_furniture_from_photos": OpSpec(_op_fit_furniture_from_photos, _schema({
        "target": {"type": "string", "description": "optional: item to refit"},
        "evidence_id": _EVIDENCE_ID,
        "kind": {"type": "string"},
    }, ["evidence_id"]), "Add / refit furniture from the photo masks (box on the floor).", None),
    "refit_wall_from_photos": OpSpec(_op_refit_wall_from_photos, _schema({
        "target": _TARGET,
        "evidence_id": _EVIDENCE_ID,
    }, ["target", "evidence_id"]), "Move a wall onto the photo edges along its normal.", "wall"),
}

PHOTO_NOTES: dict[str, str] = {
    "fit_furniture_from_photos": "Refused where the cloud is dense and shows nothing.",
    "refit_wall_from_photos": "Max 0.30 m (thin) / 0.10 m (dense); never lowers the window coverage.",
}

__all__ = ["PHOTO_NOTES", "PHOTO_OPS", "PHOTO_OP_NAMES", "opening_params_from_photos", "photo_item",
           "resolve_photo_evidence"]
