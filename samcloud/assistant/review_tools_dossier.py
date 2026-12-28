# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read tools of the object dossiers for the automatic AI review (tool tier "full", indoor and outdoor).

* ``object_dossier {element_id, max_images}``: the dossier of one element, unmodelled cluster (U001 ..) or enabled canopy candidate: IFC
  attributes, DXF depiction, fit numbers, shape, overlaps, 3D lines near it, photos; images: top view, section, photos
  (built on demand, cached; see :mod:`samcloud.assistant.dossier`);
* ``unmodelled_clusters {room_id?, min_points?}``: what the point cloud shows and the model lacks (with ready calls);
* ``lines_near {element_id | box, radius_m?}``: the 3D lines near an element / in a box;
* ``occluded_edge {wall_id}`` (indoor) / ``{point}`` (outdoor): the hidden face of a wall behind a curtain /
  wardrobe from neighbour faces, visible floor edges, glass and 3D lines -- or the road under a vehicle;
* ``best_photos {element_id, max_images}``: photos of an element / cluster from different directions.

With the P1e visual flow (a photo realism state exists for the project) ``object_dossier`` also carries the element's
photo realism (scores, signed corrections with consensus, worst photo finding) and 1-2 overlay photos (the model drawn
into full photos, privacy blur first, fail-closed) within the image budget of the turn.

All read the turn's proposal model and never change it.
"""

from __future__ import annotations

import json
import logging
from typing import Any

LOGGER = logging.getLogger(__name__)

_ID = {"type": "string", "description": "Element id / label (W003, F007, G3 ...), unmodelled cluster (U001), or enabled canopy candidate id."}
_IMAGES = {"type": "integer", "minimum": 0, "maximum": 6,
           "description": "Images returned: top view, section, then photos (plus combined splat view when available). Default 3, or 4 with a splat view; 0 = text only."}
DOSSIER_SCHEMA = {"type": "object", "properties": {"element_id": _ID, "max_images": _IMAGES}, "required": ["element_id"],
                  "additionalProperties": False}
CLUSTERS_SCHEMA = {"type": "object", "properties": {
    "room_id": {"type": "string", "description": "Indoor: only clusters in this room."},
    "min_points": {"type": "integer", "minimum": 0, "description": "Only clusters with at least this many points."},
    "limit": {"type": "integer", "minimum": 1, "maximum": 40}}, "additionalProperties": False}
LINES_SCHEMA = {"type": "object", "properties": {
    "element_id": _ID,
    "box": {"type": "object", "description": "Indoor {x: [x0, x1], y: [y0, y1]} plan metres; outdoor {e: [..], n: [..]} LV95."},
    "radius_m": {"type": "number", "minimum": 0.05, "maximum": 5.0}}, "additionalProperties": False}
OCCLUDED_SCHEMA = {"type": "object", "properties": {
    "wall_id": {"type": "string", "description": "Indoor: the wall whose hidden face is wanted."},
    "point": {"type": "object", "description": "Outdoor: LV95 {e, n} at / near a vehicle."}}, "additionalProperties": False}
PHOTOS_SCHEMA = {"type": "object", "properties": {"element_id": _ID, "max_images": {"type": "integer", "minimum": 1, "maximum": 6}},
                 "required": ["element_id"], "additionalProperties": False}

DOSSIER_DESCRIPTION = ("The object dossier of one element, unmodelled cluster (U###), or enabled canopy candidate: IFC attributes, how the DXF draws it "
                       "(outline_match), fit numbers, shape (straight / round / oblique / staircase), overlaps, 3D lines near "
                       "it, photo views and 'problems'; images: top view (points, model magenta, DXF blue, 3D lines orange), "
                       "section across it, photos from different directions (plus a combined splat render when available). Work the batch dossier by dossier.")
CLUSTERS_DESCRIPTION = ("Point clusters no model element explains and, when enabled, unproven canopy candidates (missing furniture / walls, "
                        "unmodelled structures, fence pieces, vehicles standing in a hole of the road), largest first, with a ready edit call or a warning "
                        "(outside every room = reflection?). Model each one or say why not.")
LINES_DESCRIPTION = ("3D lines (edges reconstructed from the photos) near an element or in a box: length, horizontal / "
                     "vertical, height, angle to the element axis and offset from a wall face. Evidence for straight "
                     "facades, edges hidden in the points, round or oblique edges.")
OCCLUDED_DESCRIPTION = ("Indoor {wall_id}: where a wall face really is when a curtain / wardrobe hides it: votes the faces of "
                        "neighbouring walls on the same line, the visible floor / ceiling edges, glass and 3D lines; gives a "
                        "ready align_walls_to_line call. Outdoor {point}: the road / sidewalk under a vehicle that stands in "
                        "a hole (ready fill_pavement_under call).")
PHOTOS_DESCRIPTION = ("The best photos of an element, unmodelled cluster, or enabled canopy candidate from different directions (visibility, angle, "
                      "distance), box in magenta.")


def _adapter(ctx: Any) -> Any:
    """The dossier adapter of the turn's proposal model (cached on the context while the model is unchanged)."""
    from samcloud.assistant.dossier import adapter_for
    from samcloud.assistant.settings import load_settings

    model = ctx.proposal.plan
    cached = getattr(ctx, "_dossier_adapter", None)
    if cached is not None and cached.model is model:
        return cached
    kind = "outdoor" if hasattr(model, "elements") and not hasattr(model, "walls") else "indoor"

    def loader() -> Any:
        return ctx.get_cloud()

    settings = getattr(ctx, "settings", None) or load_settings()
    adapter = adapter_for(ctx.project, str(getattr(ctx, "level_id", "") or ("site" if kind == "outdoor" else "level_1")),
                          kind, model, cloud_loader=loader,
                          canopy_candidates=bool(getattr(settings, "dossier_canopy_candidates", False)))
    try:
        ctx._dossier_adapter = adapter
    except Exception:  # noqa: BLE001 - a frozen context: no cache
        pass
    return adapter


def _item(adapter: Any, element_id: str) -> Any:
    from samcloud.assistant.dossier import canopy_candidate_item, canopy_candidates, cluster_item, unmodelled_clusters

    item = adapter.item(element_id)
    if item is not None:
        return item
    if str(element_id).upper().startswith("U"):
        for row in unmodelled_clusters(adapter):
            if row.get("id") == str(element_id).upper():
                return cluster_item(adapter, row)
    for row in canopy_candidates(adapter):
        if row.get("id") == str(element_id):
            return canopy_candidate_item(adapter, row)
    return None


def _count_images(ctx: Any, images: list[bytes]) -> None:
    stats = getattr(ctx, "stats", None)
    if isinstance(stats, dict):
        stats["images"] = stats.get("images", 0) + len(images)


def object_dossier(ctx: Any, element_id: str, max_images: int | None = None) -> tuple[dict[str, Any], list[bytes]]:
    from samcloud.assistant.dossier import DossierBuilder, dossier_dir, splats

    adapter = _adapter(ctx)
    item = _item(adapter, element_id)
    if item is None:
        return {"id": element_id, "found": False}, []
    limit = 3 if max_images is None else int(max_images)
    want_images = bool(getattr(ctx, "images_allowed", False)) and limit > 0
    builder = DossierBuilder(adapter, photos=want_images)
    dossier = builder.build(item)
    folder = dossier_dir(adapter.project, adapter.scope, item.id)
    images: list[bytes] = []
    sent_names: list[str] = []
    if want_images:
        plan_views: list[tuple[str, bytes]] = []
        photos: list[tuple[str, bytes]] = []
        for name in dossier.get("images") or []:
            if str(name).startswith("splat_"):
                continue
            try:
                raw = (folder / name).read_bytes()
            except OSError:
                continue
            if str(name).startswith("photo_"):
                photos.append((str(name), raw))
            else:
                plan_views.append((str(name), raw))
        splat_views: list[tuple[str, bytes]] = []
        for entry in dossier.get("splats") or []:
            fname = entry.get("file") if isinstance(entry, dict) else None
            if not fname:
                continue
            try:
                splat_views.append((str(entry.get("view") or "splat"), (folder / str(fname)).read_bytes()))
            except OSError:
                continue
        splat_entry: list[tuple[str, bytes]] = []
        if splat_views:
            combined = splats.combine_views(splat_views)
            if combined:
                splat_entry.append((f"splat_{'+'.join(view for view, _ in splat_views)}.jpg", combined))
        if max_images is None and splat_entry:
            limit = 4
        if getattr(item, "kind", "") == "opening" and splat_entry:
            ordered = [*plan_views, *splat_entry, *photos]
        else:
            ordered = [*plan_views, *photos[:1], *splat_entry, *photos[1:]]
        for name, raw in ordered[:limit]:
            sent_names.append(name)
            images.append(raw)
    payload = {
        key: value
        for key, value in dossier.items()
        if key not in ("key", "version", "built_s", "splat_deferred", "splat_pending", "splat_tries")
    }
    if images:
        payload["images_sent"] = sent_names
    _add_realism(ctx, item.id, payload, images, want_images, limit)
    return payload, images


DOSSIER_OVERLAYS = 2  # overlay photos of the visual flow in one dossier (at most)


def _add_realism(ctx: Any, element_id: str, payload: dict[str, Any], images: list[bytes], want_images: bool,
                 max_images: int) -> None:
    """P1e: the element's photo realism and up to :data:`DOSSIER_OVERLAYS` overlay photos (privacy-blurred,
    fail-closed) in the dossier, within ``max_images`` and the turn's image budget (the dossier's own images count)."""
    try:
        from samcloud.assistant import review_visual
        from samcloud.assistant.review_profiles import compact_mode, images_left

        holder = review_visual.holder_for_ctx(ctx)
        if holder is None:
            return
        row = review_visual.realism_row(holder, str(element_id), compact=compact_mode(ctx))
        if row is None:
            return
        payload["realism"] = row
        if not want_images:
            return
        allowed, long_side = images_left(ctx)
        count = min(DOSSIER_OVERLAYS, max(0, int(max_images) - len(images)), allowed - len(images))
        if compact_mode(ctx):
            count = min(count, 1 - min(1, len(images)))
        if count <= 0:
            return
        with review_visual.LOCK:
            geometry = review_visual.proposal_geometry(holder, ctx.proposal.plan)
        overlays, names, withheld = review_visual.overlay_images(ctx.project, holder, str(element_id), geometry, count,
                                                                 long_side)
        images.extend(overlays)
        if overlays:
            payload["overlay_photos"] = names
            stats = getattr(ctx, "stats", None)
            if isinstance(stats, dict):
                stats["overlay_images"] = stats.get("overlay_images", 0) + len(overlays)
        if withheld:
            payload["overlays_withheld"] = len(withheld)
    except Exception as error:  # noqa: BLE001 - the dossier stands without the realism part
        LOGGER.info("assistant review: dossier realism unavailable (%s)", type(error).__name__)


def _dossier_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    raw_max = arguments.get("max_images")
    if raw_max is None:
        max_images: int | None = None
    else:
        try:
            max_images = max(0, min(6, int(raw_max)))
        except (TypeError, ValueError):
            max_images = None
    payload, images = object_dossier(ctx, str(arguments.get("element_id") or ""), max_images)
    _count_images(ctx, images)
    return ToolResult(to_json(payload), images)


def _clusters_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.dossier import canopy_candidates, public_row, unmodelled_clusters
    from samcloud.assistant.tools import ToolResult, to_json

    adapter = _adapter(ctx)
    rows = [*unmodelled_clusters(adapter), *canopy_candidates(adapter)]
    room = str(arguments.get("room_id") or "")
    minimum = int(arguments.get("min_points") or 0)
    limit = int(arguments.get("limit") or 20)
    picked = [public_row(row) for row in rows if (not room or row.get("room") == room) and int(row.get("points", 0) or 0) >= minimum]
    for row in picked:
        row.pop("ring", None)
    return ToolResult(to_json({"count": len(picked), "clusters": picked[:limit],
                               "note": "object_dossier shows every listed cluster or canopy candidate with pictures and photos"}))


def _lines_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.dossier.analysis import lines_near
    from samcloud.assistant.tools import ToolResult, to_json

    adapter = _adapter(ctx)
    radius = arguments.get("radius_m")
    element_id = str(arguments.get("element_id") or "")
    if element_id:
        item = _item(adapter, element_id)
        if item is None:
            return ToolResult(to_json({"id": element_id, "found": False}))
        result = lines_near(adapter, item, radius=radius, limit=12)
        result["id"] = item.id
    else:
        box = arguments.get("box") or {}
        try:
            if adapter.kind == "outdoor":
                e0, e1 = sorted(float(v) for v in box["e"])
                n0, n1 = sorted(float(v) for v in box["n"])
                bounds = (e0 - adapter.offset[0], n0 - adapter.offset[1], e1 - adapter.offset[0], n1 - adapter.offset[1])
            else:
                x0, x1 = sorted(float(v) for v in box["x"])
                y0, y1 = sorted(float(v) for v in box["y"])
                bounds = (x0, y0, x1, y1)
        except (KeyError, TypeError, ValueError):
            return ToolResult(to_json({"error": "give element_id or a box"}), error=True)
        result = lines_near(adapter, None, box=bounds, radius=radius or 0.0, limit=12)
    return ToolResult(to_json(result))


def _occluded_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.dossier.occluded import occluded_edge_indoor, occluded_edge_outdoor
    from samcloud.assistant.tools import ToolResult, to_json

    adapter = _adapter(ctx)
    if adapter.kind == "indoor":
        wall_id = str(arguments.get("wall_id") or "")
        if not wall_id:
            return ToolResult(to_json({"error": "occluded_edge needs wall_id"}), error=True)
        return ToolResult(to_json(occluded_edge_indoor(adapter, wall_id)))
    point = arguments.get("point") or {}
    try:
        local = (float(point["e"]) - adapter.offset[0], float(point["n"]) - adapter.offset[1])
    except (KeyError, TypeError, ValueError):
        return ToolResult(to_json({"error": "occluded_edge needs point {e, n} outdoors"}), error=True)
    return ToolResult(to_json(occluded_edge_outdoor(adapter, local)))


def _photos_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    element_id = str(arguments.get("element_id") or "")
    if not getattr(ctx, "images_allowed", False):
        return ToolResult(to_json({"id": element_id, "images": 0,
                                   "note": "this model cannot see images (or images are off): judge it from the points"}))
    adapter = _adapter(ctx)
    item = _item(adapter, element_id)
    if item is None:
        return ToolResult(to_json({"id": element_id, "found": False}))
    try:
        count = max(1, min(6, int(arguments.get("max_images") or 3)))
    except (TypeError, ValueError):
        count = 3
    found = adapter.photos(item, count) or {}
    images = list(found.get("images") or [])
    _count_images(ctx, images)
    payload = {"id": item.id, "images": len(images), "views": found.get("views") or [],
               "note": found.get("reason") or "magenta = the object's box in the model; views from different directions"}
    if found.get("nearest_views"):
        payload["nearest_views"] = found["nearest_views"]
    return ToolResult(json.dumps(payload, ensure_ascii=False), images)


def dossier_read_tools(kind: str) -> list[Any]:
    """The dossier read tools (:class:`~samcloud.assistant.domains.base.ToolDef`) for a domain kind."""
    from samcloud.assistant.domains.base import ToolDef

    def schema(value: dict[str, Any]) -> dict[str, Any]:
        return json.loads(json.dumps(value))

    return [ToolDef("object_dossier", DOSSIER_DESCRIPTION, schema(DOSSIER_SCHEMA), _dossier_handler, "read"),
            ToolDef("unmodelled_clusters", CLUSTERS_DESCRIPTION, schema(CLUSTERS_SCHEMA), _clusters_handler, "read"),
            ToolDef("lines_near", LINES_DESCRIPTION, schema(LINES_SCHEMA), _lines_handler, "read"),
            ToolDef("occluded_edge", OCCLUDED_DESCRIPTION, schema(OCCLUDED_SCHEMA), _occluded_handler, "read"),
            ToolDef("best_photos", PHOTOS_DESCRIPTION, schema(PHOTOS_SCHEMA), _photos_handler, "read")]


__all__ = ["dossier_read_tools", "object_dossier"]
