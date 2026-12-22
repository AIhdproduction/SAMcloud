# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Whole-scene read tool of the automatic AI review: the overview pictures of the project (indoor and outdoor).

``scene_overview {kind, element_id}`` returns the index of :mod:`samcloud.assistant.visual.overview` together with up to
:data:`MAX_IMAGES` of those pictures (the tool result budget of one call).  ``kind`` selects the group:

* indoor: ``storey`` / ``cuts`` / ``rooms`` / ``axo`` (``all`` = storey, both cuts and the axonometric view);
* outdoor: ``site`` / ``building:<id>`` (``all`` = site overview and the first building's roof + facades).

The pictures are rendered on demand and cached; switching the tool off with ``review_scene_overview: false`` leaves it
out of the tool list.  A lean review (small context window) does not get the tool at all (it is in
``tools.REVIEW_LEAN_DROP``); :func:`scene_overview_index_text` gives the same index without pictures.

P1e visual flow (switch ``review_visual_flow``, default on; :mod:`samcloud.assistant.review_visual`):

* ``photo_overlay {element_id | photo_id, max_images}``: the model drawn into the best 1-4 FULL photos of an element (or
  into one named photo): edges coloured by type, scene-occluded edges dashed, the element boxed in red, its photo
  finding as caption -- drawn from the turn's proposal, so an edit of this turn is visible at once;
* ``mismatch_hotspots {element_id | region}``: the worst photo findings (text: measure, signed size, photo) and contact
  sheets of overlay crops (4 per image); without arguments the whole scope worst-first (the visual pass);
* ``rerender_check {element_ids}``: realism of the turn's edits, old vs new per element plus the headline (incremental);
* ``compare_to_photos {element_ids, max_images}``: photo agreement of the current model per element (offset in cm and
  photo pixels, move_m, overlays), against the previous comparison: the compare -> edit -> compare loop;
* ``facade_elevation {building, side}`` (outdoor): the orthographic facade elevation of the overview set.

Every photo passes the privacy blur (``privacy_image``, fail-closed: no mask = the photo is withheld and only the text
stays).  The image budget of the provider profile holds per call and per turn (``review_images_per_call`` /
``review_images_per_turn`` of the turn settings); a model that cannot see images gets the text only.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any

LOGGER = logging.getLogger(__name__)

MAX_IMAGES = 4
_ID = {
    "type": "string",
    "description": "Outdoor: building id whose roof and facades are wanted (also 'building:<id>').",
}
_KIND = {
    "type": "string",
    "description": "Group: indoor storey | cuts | rooms | axo; outdoor site | building:<id>; 'all' = the default group.",
}
SCENE_OVERVIEW_SCHEMA = {
    "type": "object",
    "properties": {"kind": _KIND, "element_id": _ID},
    "additionalProperties": False,
}
SCENE_OVERVIEW_DESCRIPTION = (
    "Whole-scene context pictures of the project (rendered + cached): indoors the storey top view (points + walls, "
    "openings, furniture, room names and ids), horizontal cuts at 0.90 m / 1.50 m, one cut per room through its long "
    "axis and an axonometric view; outdoors the site overview (buildings with ids, pavement / terrain, fences, trees, "
    "curbs, manholes) and, per building, a roof top view (DSM-coloured points + roof edges and beams) and one "
    "orthographic elevation per main facade (wall points + modelled windows / doors + ground / eaves line). "
    "The answer is the index of what each picture shows; at most 4 pictures are attached per call. No photos are "
    "projected yet. Use it for the whole-scene context before the per-object dossiers."
)


def scene_overview_enabled() -> bool:
    """True when ``review_scene_overview`` is on (default true); a broken settings read keeps it off."""
    try:
        from samcloud.assistant.settings import load_settings

        return bool(getattr(load_settings(), "review_scene_overview", True))
    except Exception as error:  # noqa: BLE001 - registration must never break the review
        LOGGER.info("scene overview: settings unavailable (%s)", type(error).__name__)
        return False


def _domain_kind(ctx: Any) -> str:
    domain = getattr(ctx, "domain", None)
    kind = str(getattr(domain, "kind", "") or "")
    return "outdoor" if kind == "outdoor" else "indoor"


def _scope(ctx: Any, domain_kind: str) -> str:
    return str(
        getattr(ctx, "level_id", "")
        or ("site" if domain_kind == "outdoor" else "level_1")
    )


def _select(
    images: list[dict[str, Any]], kind: str, element_id: str | None
) -> list[dict[str, Any]]:
    """Ordered pictures for the requested group (never more than :data:`MAX_IMAGES`)."""
    kind = str(kind or "all").strip().lower()
    if element_id:
        return [
            image for image in images if str(image.get("element_id")) == str(element_id)
        ][:MAX_IMAGES]
    if kind.startswith("building:"):
        wanted = kind.split(":", 1)[1].strip()
        return [image for image in images if str(image.get("element_id")) == wanted][
            :MAX_IMAGES
        ]
    if kind == "cuts":
        wanted = {"cut"}
    elif kind in ("storey", "room", "rooms", "axo", "site", "roof", "facade"):
        wanted = {"room"} if kind == "rooms" else {kind}
    else:  # "all" or an unknown group: the default set
        wanted = (
            {"storey", "cut", "axo", "room"}
            if any(image.get("kind") == "storey" for image in images)
            else {"site", "roof", "facade"}
        )
    # indoor "all": storey, both cuts, axo; outdoor "all": site, roof, then facades
    order = {
        "storey": 0,
        "cut": 1,
        "axo": 2,
        "room": 3,
        "site": 0,
        "roof": 1,
        "facade": 2,
    }
    picked = [image for image in images if image.get("kind") in wanted]
    picked.sort(key=lambda image: order.get(str(image.get("kind")), 9))
    return picked[:MAX_IMAGES]


def scene_overview(
    ctx: Any, kind: str = "all", element_id: str | None = None
) -> tuple[dict[str, Any], list[bytes]]:
    """Index + up to four PNGs of the overview set of the turn's project (see the module doc)."""
    from samcloud.assistant.visual.overview import build_overview, overview_dir

    project = getattr(ctx, "project", None)
    if project is None:
        return {"error": "the turn has no project", "images": 0}, []
    domain_kind = _domain_kind(ctx)
    scope = _scope(ctx, domain_kind)
    try:
        cloud = ctx.cloud_or_none() if hasattr(ctx, "cloud_or_none") else None
        index = build_overview(
            project, scope, domain_kind, model=ctx.proposal.plan, cloud=cloud
        )
    except Exception as error:  # noqa: BLE001 - the review continues without overviews
        LOGGER.warning(
            "assistant review: scene overview unavailable (%s: %s)",
            type(error).__name__,
            error,
        )
        return {
            "kind": kind,
            "scope": scope,
            "images": [],
            "error": f"overview unavailable ({type(error).__name__})",
        }, []
    selected = _select(index.get("images") or [], str(kind), element_id)
    images: list[bytes] = []
    if bool(getattr(ctx, "images_allowed", False)):
        from samcloud.assistant.review_profiles import images_left

        allowed, _long_side = images_left(ctx)
        if getattr(getattr(ctx, "settings", None), "review_images_per_call", None) is not None:
            selected = selected[:allowed]  # the provider profile's image budget (only in a review turn)
        folder = overview_dir(project, scope)
        for entry in selected:
            try:
                images.append((folder / str(entry.get("name"))).read_bytes())
            except OSError:
                continue
        selected = selected[: len(images)]
    stats = getattr(ctx, "stats", None)
    if isinstance(stats, dict):
        stats["images"] = stats.get("images", 0) + len(images)
    payload = {
        "kind": str(kind or "all"),
        "scope": scope,
        "cached": bool(index.get("cached")),
        "image_count": index.get("image_count", len(index.get("images") or [])),
        "returned": [str(entry.get("name")) for entry in selected[: len(images)]],
        "index": index.get("images") or [],
        "note": (
            "index of the overview pictures; the attached images are the requested group (max 4 per call)"
            if images
            else "text-only index (this model cannot see images, images are off, or a lean review): "
            "the index says what each picture shows"
        ),
    }
    return payload, images


def _handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    payload, images = scene_overview(
        ctx, str(arguments.get("kind") or "all"), arguments.get("element_id")
    )
    if str(arguments.get("kind") or "all") in ("all", "storey"):
        deviation = _furniture_deviation(ctx)
        if deviation:
            payload["furniture_deviation"] = deviation
    return ToolResult(to_json(payload), images)


def _furniture_deviation(ctx: Any) -> dict[str, Any] | None:
    """Deviation QA of the indoor furniture (worst items first), computed once per review turn; never raises."""
    stats = getattr(ctx, "stats", None)
    if isinstance(stats, dict) and "furniture_deviation" in stats:
        return stats["furniture_deviation"]
    plan = getattr(getattr(ctx, "proposal", None), "plan", None)
    if plan is None or not getattr(plan, "furniture", None) or getattr(ctx, "project", None) is None:
        return None
    try:
        from samcloud.bim.deviation_qa import deviation_report

        report = deviation_report(ctx.project, str(ctx.level_id), plan)
        keys = ("id", "label", "rmse_m", "p90_m", "size_delta_m", "wall_penetration_m2", "floor_gap_m", "overlaps", "supported_by", "instance_mismatch")
        worst = sorted(report.get("furniture") or [], key=lambda row: -(row.get("p90_m") or 0))[:8]
        result = {"summary": {k: v for k, v in (report.get("summary") or {}).items() if k != "worst_furniture"},
                  "worst": [{k: row[k] for k in keys if k in row} for row in worst],
                  "note": "model vs scan per item (m); unclean items: furniture_shape_probe, then set_furniture_structure"}
    except Exception as error:  # noqa: BLE001 - an overview without the deviation table
        LOGGER.warning("assistant review: furniture deviation unavailable (%s)", error)
        result = None
    if isinstance(stats, dict):
        stats["furniture_deviation"] = result
    return result


def scene_overview_read_tools(domain_kind: str = "indoor") -> list[Any]:
    """``[ToolDef("scene_overview")]`` when the switch is on, else ``[]`` (indoor / outdoor review)."""
    if not scene_overview_enabled():
        return []
    from samcloud.assistant.domains.base import ToolDef

    description = SCENE_OVERVIEW_DESCRIPTION
    if str(domain_kind) == "indoor":
        description += " Groups: storey, cuts, rooms, axo."
    else:
        description += " Groups: site, building:<id>."
    return [
        ToolDef(
            "scene_overview",
            description,
            json.loads(json.dumps(SCENE_OVERVIEW_SCHEMA)),
            _handler,
            "read",
        )
    ]


# ------------------------------------------------------------------------------------- P1e visual flow tools
PHOTO_OVERLAY_SCHEMA = {
    "type": "object",
    "properties": {
        "element_id": {"type": "string", "description": "Element whose best photos are wanted (W003, F007, B2 ...)."},
        "photo_id": {"type": "string", "description": "Or one photo by name (as the hotspots name it)."},
        "max_images": {"type": "integer", "minimum": 1, "maximum": 4, "description": "Photos returned (default 2)."},
    },
    "additionalProperties": False,
}
PHOTO_OVERLAY_DESCRIPTION = (
    "The model drawn into the best full photos of an element (1-4, best views first) or into one named photo: edges "
    "coloured by type (walls magenta, openings blue, furniture orange ...), edges hidden behind the real scene dashed "
    "and faded, the element boxed in red, its photo finding as caption. Drawn from THIS turn's proposal, so after an "
    "edit you see the new position. Persons and screens are blurred; a photo without a privacy mask is withheld.")
HOTSPOTS_SCHEMA = {
    "type": "object",
    "properties": {
        "element_id": {"type": "string", "description": "Only the findings of this element."},
        "region": {"type": "object", "description": "Only elements in a box: indoor {x: [x0, x1], y: [y0, y1]} plan "
                   "metres; outdoor {e: [..], n: [..]} LV95. Omit both for the whole scope, worst first."},
        "max_images": {"type": "integer", "minimum": 0, "maximum": 4,
                       "description": "Contact sheets returned (4 overlays each, default 1; 0 = text only)."},
    },
    "additionalProperties": False,
}
HOTSPOTS_DESCRIPTION = (
    "Where the model disagrees with the photos, worst first: per finding the element, the photo, the measure (depth = "
    "face in front of / behind the measured surface, edges = model edge off the photo edge, silhouette = the photo "
    "labels show something else, seen_empty = the camera sees through it), the signed size and whether several photos "
    "agree; per element the realism scores and the correction move_m [dx, dy, dz] in plan metres (where to move it). "
    "Images: contact sheets of the overlays (4 photos per image).")
RERENDER_SCHEMA = {
    "type": "object",
    "properties": {"element_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 12,
                                   "description": "Elements you edited in this turn."}},
    "required": ["element_ids"],
    "additionalProperties": False,
}
RERENDER_DESCRIPTION = (
    "Measure the photo realism of your edits of THIS turn before you finish: the changed elements are compared with "
    "the photos again (only the photos that see them) - old vs new score per element and the headline realism. Keep an "
    "edit only when it gets better; an edit that lowers an element's realism is taken back after the batch anyway.")
COMPARE_SCHEMA = {
    "type": "object",
    "properties": {"element_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 8,
                                   "description": "Elements to compare with the photos (the turn's current model)."},
                   "max_images": {"type": "integer", "minimum": 0, "maximum": 4,
                                  "description": "Overlay photos to attach (default 2; 0 = numbers only)."}},
    "required": ["element_ids"],
    "additionalProperties": False,
}
COMPARE_DESCRIPTION = (
    "Compare elements of the CURRENT model (this turn's edits included) with the capture photos: per element the photo "
    "agreement 0..100 (depth + edges + silhouette), the offset model minus photo in cm and in photo pixels, move_m = "
    "where to move it (plan frame, with multi-view consensus) and overlay photos (model edges drawn in, element boxed). "
    "Loop: compare -> edit -> compare again; every repeat shows before / change / verdict per element. Keep an edit "
    "only when the agreement rises.")
FACADE_SCHEMA = {
    "type": "object",
    "properties": {
        "building": {"type": "string", "description": "Building id."},
        "side": {"type": "string", "description": "north | east | south | west | 1-4 (facade number) | all."},
    },
    "required": ["building"],
    "additionalProperties": False,
}
FACADE_DESCRIPTION = (
    "Orthographic elevation of one facade of a building (wall points within the facade band, modelled windows magenta "
    "and doors blue, ground and eaves line) from the overview set, with the building's photo realism.")
COMPASS = {"east": 0.0, "north": 90.0, "west": 180.0, "south": 270.0}


def _count(ctx: Any, images: list[bytes], overlays: int) -> None:
    stats = getattr(ctx, "stats", None)
    if isinstance(stats, dict):
        stats["images"] = stats.get("images", 0) + len(images)
        stats["overlay_images"] = stats.get("overlay_images", 0) + int(overlays)


def _no_realism(element_id: str = "") -> dict[str, Any]:
    return {"id": element_id or None, "images": 0,
            "note": "no photo realism for this project (no measured photos): judge from the points and the dossier"}


def _int(value: Any, default: int, low: int, high: int) -> int:
    try:
        number = int(value if value is not None else default)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


def _region_ids(ctx: Any, region: Any) -> list[str] | None:
    """Element ids whose position lies in the region box (None: no usable region)."""
    if not isinstance(region, dict):
        return None
    domain = getattr(ctx, "domain", None)
    try:
        if "e" in region and "n" in region:
            x0, x1 = sorted(float(v) for v in region["e"])
            y0, y1 = sorted(float(v) for v in region["n"])
        else:
            x0, x1 = sorted(float(v) for v in region["x"])
            y0, y1 = sorted(float(v) for v in region["y"])
        rows = domain.element_list(model=ctx.proposal.plan)
    except Exception:  # noqa: BLE001 - not a usable box
        return None
    from samcloud.assistant.review import _position

    out = []
    for row in rows:
        if not isinstance(row, dict) or row.get("id") is None:
            continue
        x, y = _position(row)
        if x0 <= x <= x1 and y0 <= y <= y1:
            out.append(str(row["id"]))
    return out


def photo_overlay(ctx: Any, element_id: str = "", photo_id: str = "", max_images: int = 2
                  ) -> tuple[dict[str, Any], list[bytes]]:
    """Overlay photos of an element (or one named photo) and its realism text (see the module doc)."""
    from samcloud.assistant import review_visual
    from samcloud.assistant.review_profiles import compact_mode, images_left

    holder = review_visual.holder_for_ctx(ctx)
    if holder is None:
        return _no_realism(element_id), []
    allowed, long_side = images_left(ctx)
    count = min(int(max_images), allowed)
    compact = compact_mode(ctx)
    payload: dict[str, Any] = {"id": element_id or None, "photo": photo_id or None}
    if element_id:
        row = review_visual.realism_row(holder, element_id, compact=compact)
        payload["realism"] = row if row is not None else "not measured (new or hidden in every measured photo)"
        payload["findings"] = [item.get("text") for item in
                               review_visual.hotspot_rows(holder, 2 if compact else 4, [element_id])]
    if count <= 0:
        payload["images"] = 0
        payload["note"] = ("image budget of this turn used up: the findings above are the text of the overlays"
                           if bool(getattr(ctx, "images_allowed", False)) else
                           "this model sees no images: the findings above are the text of the overlays")
        return payload, []
    try:
        with review_visual.LOCK:
            geometry = review_visual.proposal_geometry(holder, ctx.proposal.plan)
        if photo_id:
            view = review_visual.view_by_name(holder, photo_id)
            if view is None:
                return {**payload, "images": 0, "error": f"photo {photo_id} is not among the measured photos"}, []
            images, names, withheld = review_visual.overlay_images(ctx.project, holder, element_id or "", geometry, 1,
                                                                   long_side, views=[view])
        else:
            images, names, withheld = review_visual.overlay_images(ctx.project, holder, element_id, geometry, count,
                                                                   long_side)
    except Exception as error:  # noqa: BLE001 - the text stays
        LOGGER.warning("assistant review: photo overlay failed (%s: %s)", type(error).__name__, error)
        return {**payload, "images": 0, "error": f"overlay failed ({type(error).__name__})"}, []
    _count(ctx, images, len(images))
    payload.update(images=len(images), photos=names)
    if withheld:
        payload["withheld"] = len(withheld)
        payload["withheld_note"] = "photo withheld: privacy mask missing (or unreadable)"
    if not images and element_id and not payload.get("findings"):
        payload["note"] = "no measured photo shows this element"
    return payload, images


def mismatch_hotspots(ctx: Any, element_id: str = "", region: Any = None, max_images: int = 1
                      ) -> tuple[dict[str, Any], list[bytes]]:
    """The worst photo findings (of an element, a region or the whole scope) and contact sheets of their overlays."""
    from samcloud.assistant import review_visual
    from samcloud.assistant.review_profiles import compact_mode, images_left

    holder = review_visual.holder_for_ctx(ctx)
    if holder is None:
        return _no_realism(element_id), []
    compact = compact_mode(ctx)
    ids = [element_id] if element_id else _region_ids(ctx, region)
    limit = 6 if compact else 16
    payload: dict[str, Any] = {"scope": "element" if element_id else "region" if ids is not None else "all"}
    result = holder.state.result
    if result is not None:
        payload["headline"] = {"realism": None if result.score is None else round(result.score, 1),
                               "photos": len(holder.state.views)}
    payload["findings"] = review_visual.hotspot_rows(holder, limit, ids)
    if ids is None:
        payload["worst_elements"] = review_visual.worst_elements(holder, 6 if compact else 12, compact=compact)
    else:
        rows = {key: review_visual.realism_row(holder, key, compact=compact) for key in ids[:limit]}
        payload["elements"] = {key: value for key, value in rows.items() if value is not None}
    allowed, long_side = images_left(ctx)
    sheets = min(int(max_images), allowed)
    images: list[bytes] = []
    overlays = 0
    if sheets > 0 and payload["findings"]:
        try:
            with review_visual.LOCK:
                images, info = review_visual.contact_sheet_images(
                    ctx.project, holder, str(getattr(ctx, "level_id", "") or ""), sheets=sheets, long_side=long_side,
                    element_ids=ids)
            overlays = int(info.get("tiles", 0)) if images else 0
            payload["overlays"] = overlays
            if info.get("withheld"):
                payload["withheld"] = len(info["withheld"])
                payload["withheld_note"] = "photo withheld: privacy mask missing (or unreadable)"
        except Exception as error:  # noqa: BLE001 - the text stays
            LOGGER.warning("assistant review: contact sheets failed (%s: %s)", type(error).__name__, error)
            payload["error"] = f"contact sheets failed ({type(error).__name__})"
            images = []
    _count(ctx, images, overlays)
    payload["images"] = len(images)
    if images:
        payload["note"] = "contact sheets: 4 photos per image, worst first; red box = the finding, caption = its text"
    return payload, images


def rerender_check_tool(ctx: Any, element_ids: list[str]) -> dict[str, Any]:
    """Old vs new photo realism of the turn's edits (see :func:`samcloud.assistant.review_visual.rerender_check`)."""
    from samcloud.assistant import review_visual

    holder = review_visual.holder_for_ctx(ctx)
    if holder is None:
        return _no_realism()
    try:
        return review_visual.rerender_check(holder, ctx.proposal.plan, element_ids)
    except Exception as error:  # noqa: BLE001 - the model goes on without the check
        LOGGER.warning("assistant review: rerender check failed (%s: %s)", type(error).__name__, error)
        return {"error": f"re-measure failed ({type(error).__name__})"}


def compare_to_photos(ctx: Any, element_ids: list[str], max_images: int = 2) -> tuple[dict[str, Any], list[bytes]]:
    """Photo agreement of elements of the turn's proposal + overlays (:func:`samcloud.assistant.photo_compare.compare`);
    the previous comparison of the same elements is kept on the realism state for the before / change / verdict."""
    from samcloud.assistant import photo_compare, review_visual
    from samcloud.assistant.review_profiles import images_left

    domain = getattr(ctx, "domain", None)
    kind = "outdoor" if str(getattr(domain, "kind", "") or "") == "outdoor" else "indoor"
    try:
        holder = review_visual.holder_for_ctx(ctx)
        if holder is None or not holder.state.views:
            holder = photo_compare.holder_for(ctx.project, kind, str(getattr(ctx, "level_id", "") or ""))
    except Exception as error:  # noqa: BLE001 - no photos to compare with
        LOGGER.info("assistant review: photo comparison unavailable (%s)", type(error).__name__)
        holder = None
    if holder is None:
        return _no_realism(), []
    memory = getattr(holder, "photo_compare_memory", None)
    if not isinstance(memory, dict):
        memory = {}
        holder.photo_compare_memory = memory
    try:
        payload, geometry = photo_compare.compare(holder, ctx.proposal.plan, element_ids, memory)
    except Exception as error:  # noqa: BLE001 - the model goes on without the comparison
        LOGGER.warning("assistant review: photo comparison failed (%s: %s)", type(error).__name__, error)
        return {"error": f"photo comparison failed ({type(error).__name__})"}, []
    allowed, long_side = images_left(ctx)
    budget = min(int(max_images), allowed)
    measured = [row["id"] for row in payload["elements"] if row.get("agreement") is not None]
    images: list[bytes] = []
    withheld = 0
    for index, element_id in enumerate(measured):
        share = (budget - len(images)) // max(1, len(measured) - index)  # spread the images over the elements
        if share <= 0:
            continue
        try:
            with review_visual.LOCK:
                found, names, held = review_visual.overlay_images(ctx.project, holder, element_id, geometry, share, long_side)
        except Exception as error:  # noqa: BLE001 - the numbers stay
            LOGGER.info("assistant review: comparison overlay failed (%s)", type(error).__name__)
            continue
        images.extend(found)
        withheld += len(held)
        for row in payload["elements"]:
            if row["id"] == element_id and names:
                row["overlay_photos"] = names
    _count(ctx, images, len(images))
    payload["images"] = len(images)
    if not getattr(holder, "depth", True):
        payload["depth"] = False  # measured on photo edges + silhouettes only (no depth maps)
    if withheld:
        payload["withheld"] = withheld
        payload["withheld_note"] = "photo withheld: privacy mask missing (or unreadable)"
    return payload, images


def _facade_azimuths(ctx: Any, building: str) -> list[float]:
    try:
        from samcloud.assistant.visual import overview

        adapter = overview._adapter(ctx.project, _scope(ctx, "outdoor"), "outdoor", ctx.proposal.plan, None)
        for item in adapter.items:
            if str(item.id) == str(building):
                azimuths = []
                for plane in overview._facade_planes(item):
                    normal = plane.get("normal")
                    azimuths.append((math.degrees(math.atan2(float(normal[1]), float(normal[0]))) + 360.0) % 360.0)
                return azimuths
    except Exception:  # noqa: BLE001 - no azimuths: the side is chosen by number
        return []
    return []


def facade_elevation(ctx: Any, building: str, side: str = "all") -> tuple[dict[str, Any], list[bytes]]:
    """The facade elevation(s) of a building from the overview set (outdoor)."""
    from samcloud.assistant import review_visual
    from samcloud.assistant.review_profiles import images_left

    if _domain_kind(ctx) != "outdoor":
        return {"error": "facade_elevation is for outdoor buildings; indoors use scene_overview cuts"}, []
    payload, _ = scene_overview(_TextOnly(ctx), f"building:{building}", None)
    entries = [entry for entry in (payload.get("index") or [])
               if entry.get("kind") == "facade" and str(entry.get("element_id")) == str(building)]
    wanted = str(side or "all").strip().lower()
    chosen = entries
    if wanted.isdigit():
        chosen = entries[int(wanted) - 1:int(wanted)] if 0 < int(wanted) <= len(entries) else []
    elif wanted in COMPASS:
        azimuths = _facade_azimuths(ctx, building)
        if azimuths and len(azimuths) == len(entries):
            target = COMPASS[wanted]
            best = min(range(len(entries)), key=lambda i: abs(((azimuths[i] - target) + 180.0) % 360.0 - 180.0))
            chosen = [entries[best]]
    result: dict[str, Any] = {"building": building, "side": wanted, "facades": entries, "returned": []}
    holder = review_visual.holder_for_ctx(ctx)
    if holder is not None:
        result["realism"] = review_visual.realism_row(holder, building)
    images: list[bytes] = []
    allowed, _long_side = images_left(ctx)
    if allowed > 0 and chosen:
        from samcloud.assistant.visual.overview import overview_dir

        folder = overview_dir(ctx.project, _scope(ctx, "outdoor"))
        for entry in chosen[:allowed]:
            try:
                images.append((folder / str(entry.get("name"))).read_bytes())
                result["returned"].append(entry.get("name"))
            except OSError:
                continue
    if not entries:
        result["note"] = "no facade elevation for this building (no footprint / overview unavailable)"
    _count(ctx, images, 0)
    return result, images


class _TextOnly:
    """A view of a tool context that sees no images and counts nothing (to read the overview index only)."""

    images_allowed = False
    stats = None

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ctx, name)


def _photo_overlay_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    element_id = str(arguments.get("element_id") or "").strip()
    photo_id = str(arguments.get("photo_id") or "").strip()
    if not element_id and not photo_id:
        return ToolResult(to_json({"error": "photo_overlay needs element_id or photo_id"}), error=True)
    payload, images = photo_overlay(ctx, element_id, photo_id, _int(arguments.get("max_images"), 2, 1, 4))
    return ToolResult(to_json(payload), images)


def _hotspots_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    payload, images = mismatch_hotspots(ctx, str(arguments.get("element_id") or "").strip(), arguments.get("region"),
                                        _int(arguments.get("max_images"), 1, 0, 4))
    return ToolResult(to_json(payload), images)


def _rerender_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    ids = arguments.get("element_ids") or []
    if isinstance(ids, str):
        ids = [ids]
    if not isinstance(ids, list) or not ids:
        return ToolResult(to_json({"error": "rerender_check needs element_ids"}), error=True)
    payload = rerender_check_tool(ctx, [str(item) for item in ids][:12])
    images: list[bytes] = []
    changed = [row for row in payload.get("elements") or [] if isinstance(row, dict) and row.get("changed")]
    if changed:  # Comparison sheet photo | before | after | overlay of the changed elements
        try:
            from samcloud.assistant.review_sheets import sheets_for_models

            images, notes = sheets_for_models(ctx, getattr(ctx, "plan", None), ctx.proposal.plan, changed,
                                              label="check")
            if notes:
                payload["sheets"] = notes
            if images:
                payload["sheet_note"] = ("attached: per element photo | model before | model after | overlay, the "
                                         "caption has the photo realism before -> after")
        except Exception as error:  # noqa: BLE001 - the numbers stay
            LOGGER.info("assistant review: comparison sheet failed (%s)", type(error).__name__)
            images = []
    return ToolResult(to_json(payload), images)


def _compare_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    ids = arguments.get("element_ids") or []
    if isinstance(ids, str):
        ids = [ids]
    if not isinstance(ids, list) or not ids:
        return ToolResult(to_json({"error": "compare_to_photos needs element_ids"}), error=True)
    payload, images = compare_to_photos(ctx, [str(item) for item in ids][:8], _int(arguments.get("max_images"), 2, 0, 4))
    return ToolResult(to_json(payload), images, error=bool(payload.get("error")))


def _facade_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    building = str(arguments.get("building") or "").strip()
    if not building:
        return ToolResult(to_json({"error": "facade_elevation needs building"}), error=True)
    payload, images = facade_elevation(ctx, building, str(arguments.get("side") or "all"))
    return ToolResult(to_json(payload), images, error=bool(payload.get("error")))


def visual_flow_tools_enabled() -> bool:
    try:
        from samcloud.assistant.settings import load_settings

        return bool(getattr(load_settings(), "review_visual_flow", True))
    except Exception:  # noqa: BLE001 - registration must never break the review
        return False


def visual_flow_read_tools(domain_kind: str = "indoor") -> list[Any]:
    """The P1e visual tools (``photo_overlay``, ``mismatch_hotspots``, ``rerender_check``, ``compare_to_photos``, outdoors also
    ``facade_elevation``) when ``review_visual_flow`` is on, else ``[]``."""
    if not visual_flow_tools_enabled():
        return []
    from samcloud.assistant.domains.base import ToolDef

    def schema(value: dict[str, Any]) -> dict[str, Any]:
        return json.loads(json.dumps(value))

    tools = [
        ToolDef("photo_overlay", PHOTO_OVERLAY_DESCRIPTION, schema(PHOTO_OVERLAY_SCHEMA), _photo_overlay_handler, "read"),
        ToolDef("mismatch_hotspots", HOTSPOTS_DESCRIPTION, schema(HOTSPOTS_SCHEMA), _hotspots_handler, "read"),
        ToolDef("rerender_check", RERENDER_DESCRIPTION, schema(RERENDER_SCHEMA), _rerender_handler, "read"),
        ToolDef("compare_to_photos", COMPARE_DESCRIPTION, schema(COMPARE_SCHEMA), _compare_handler, "read"),
    ]
    if str(domain_kind) == "outdoor":
        tools.append(ToolDef("facade_elevation", FACADE_DESCRIPTION, schema(FACADE_SCHEMA), _facade_handler, "read"))
    return tools


__all__ = [
    "MAX_IMAGES",
    "SCENE_OVERVIEW_DESCRIPTION",
    "SCENE_OVERVIEW_SCHEMA",
    "compare_to_photos",
    "facade_elevation",
    "mismatch_hotspots",
    "photo_overlay",
    "rerender_check_tool",
    "scene_overview",
    "scene_overview_enabled",
    "scene_overview_read_tools",
    "visual_flow_read_tools",
]
