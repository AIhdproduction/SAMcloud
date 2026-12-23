# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Visual flow of the automatic AI review (P1e): the photo realism of the model drives the review.

Everything the review needs from :mod:`samcloud.assistant.visual.realism`, in one place:

* :func:`start_realism`: the realism state of the review, created ONCE per review (``state_for(create=True)``, cached
  per project / scope) and brought to the review's base model; ``None`` without registered photos / depth maps (then
  the visual flow stays off and the review runs exactly as before);
* the per-element realism row of the dossiers and batches (:func:`realism_row`: scores, the signed correction in the
  plan frame with multi-view consensus, the worst photo finding) and the hotspot list (:func:`hotspot_rows`);
* overlays: the model drawn into a full photo (:func:`render_overlay`, scene-occluded edges dashed, the element boxed)
  and contact sheets of the worst hotspots (:func:`contact_sheet_images`); EVERY photo passes
  :func:`samcloud.assistant.visual.privacy_masks.privacy_image` first (fail-closed: no valid mask = the photo is
  withheld, the hotspot stays as text);
* :func:`rerender_check`: the realism of the turn's proposal against the measured state (incremental ``rescore`` of the
  changed elements, then restored) -- old vs new per element and the headline;
* the visual pass: :func:`parse_todo` reads the todo list of the model's answer, :func:`seed_batches` puts the todo
  elements in the first batches (every element still exactly once);
* :class:`RealismCheck`: the per-element realism the score guard's check loop compares after every stored batch.

A re-entrant lock serialises every access to the shared state (tool calls, the guard, the scorecard's own update).
Nothing here raises into the review.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from samcloud.core.images import read_stored

LOGGER = logging.getLogger(__name__)

LOCK = threading.RLock()
MAX_TODO = 40
TODO_PRIORITY_MAX = 3
CAPTION_CHARS = 120
HIGHLIGHT_BGR = (0, 0, 255)


# ------------------------------------------------------------------------------------------------------ switches
def visual_flow_enabled(settings: Any) -> bool:
    return bool(getattr(settings, "review_visual_flow", True))


def realism_scope(kind: str, scope: str) -> str:
    return "site" if str(kind) == "outdoor" else str(scope or "level_1")


def holder_of(project: Any, scope: str, kind: str) -> Any:
    """The realism state of a project / scope if it exists (never builds one)."""
    if project is None:
        return None
    try:
        from samcloud.assistant.visual import realism

        kind = "outdoor" if str(kind) == "outdoor" else "indoor"
        return realism.state_for(project, kind, realism_scope(kind, scope))
    except Exception:  # noqa: BLE001 - no state: the visual tools answer with text
        return None


def holder_for_ctx(ctx: Any) -> Any:
    domain = getattr(ctx, "domain", None)
    kind = "outdoor" if str(getattr(domain, "kind", "") or "") == "outdoor" else "indoor"
    return holder_of(getattr(ctx, "project", None), str(getattr(ctx, "level_id", "") or ""), kind)


def start_realism(project: Path, scope: str, kind: str, base: Any, log: Any = None, *, allow_depthless: bool = False) -> Any:
    """The realism state of this review: created once (``state_for(create=True)``, cached) and updated to ``base``.

    ``None`` when the project has no measurable photos (no dense views; no depth maps unless ``allow_depthless``,
    setting ``photo_realism_without_depth``) or the measurement failed."""
    from samcloud.assistant.visual import realism

    kind = "outdoor" if str(kind) == "outdoor" else "indoor"
    started = time.monotonic()
    try:
        with LOCK:
            holder = realism.state_for(project, kind, realism_scope(kind, scope), create=True,
                                       allow_depthless=allow_depthless)
            if holder is None or not holder.state.views:
                return None
            if base is not None:
                holder.update(base)
    except Exception as error:  # noqa: BLE001 - the review runs without the visual flow
        LOGGER.info("assistant review: photo realism unavailable (%s: %s)", type(error).__name__, error)
        if callable(log):
            log(f"visual flow: photo realism unavailable ({type(error).__name__}) - previous flow")
        return None
    result = holder.state.result
    if result is None or not result.elements:
        return None
    if callable(log):
        score = result.score
        log(f"visual flow: photo realism measured in {time.monotonic() - started:.0f} s over {len(holder.state.views)} "
            f"photos, {len(result.elements)} elements, {len(result.hotspots)} hotspots"
            + (f", realism {score:.1f}/100" if score is not None else ""))
    return holder


# ------------------------------------------------------------------------------------------------- plan frame
def _direction_to_plan(holder: Any, vector: Iterable[float]) -> np.ndarray | None:
    """A camera-frame direction in the plan / scene frame (the inverse of the linear part of the camera mapping)."""
    try:
        transform = holder.model.transform
        basis = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        mapped = np.asarray(transform(basis), dtype=np.float64)
        jacobian = (mapped[1:] - mapped[0]).T  # columns = images of the plan axes
        direction = np.linalg.solve(jacobian, np.asarray(list(vector), dtype=np.float64))
        norm = float(np.linalg.norm(direction))
        return direction / norm if norm > 1e-12 else None
    except Exception:  # noqa: BLE001 - no plan direction: the magnitude stays
        return None


def correction(holder: Any, offset: Any) -> dict[str, Any] | None:
    """The signed correction of an offset estimate in the plan frame: ``move_m`` = where the element should go (the
    measured offset is model minus photo), with the views that agree."""
    if offset is None:
        return None
    magnitude = float(getattr(offset, "magnitude_m", 0.0) or 0.0)
    row: dict[str, Any] = {"m": round(magnitude, 3), "consensus": bool(getattr(offset, "consensus", False)),
                           "views": f"{int(getattr(offset, 'agree_views', 0) or 0)}/"
                                    f"{int(getattr(offset, 'informative_views', 0) or 0)}"}
    direction = _direction_to_plan(holder, getattr(offset, "vector_m", None) or [0.0, 0.0, 0.0])
    if direction is not None and magnitude > 0:
        row["move_m"] = [round(float(-value * magnitude), 3) for value in direction]
    return row


def _rounded(value: Any, digits: int = 2) -> Any:
    return None if value is None else round(float(value), digits)


def realism_row(holder: Any, element_id: str, *, compact: bool = False) -> dict[str, Any] | None:
    """The photo realism of one element for a batch / dossier: scores (0..1), the signed corrections from the depth
    and the edge comparison (plan frame, ``move_m`` = where to move it, with the agreeing views) and its worst photo
    finding.  None when the element is not measured."""
    result = getattr(getattr(holder, "state", None), "result", None)
    element = None if result is None else result.elements.get(str(element_id))
    if element is None:
        return None
    row: dict[str, Any] = {"score": _rounded(element.score), "photos": int(element.views)}
    if not compact:
        row.update(depth=_rounded(element.depth_score), edges=_rounded(element.edge_score),
                   silhouette=_rounded(element.silhouette))
    for name, offset in (("depth_offset", element.depth_offset), ("edge_offset", element.edge_offset)):
        item = correction(holder, offset)
        if item is not None and item["m"] >= 0.04:
            row[name] = item
    if element.seen_empty:
        row["seen_empty"] = f"the camera sees through it in {int(element.seen_empty_views)} photos"
    if element.hotspots:
        row["worst"] = str(element.hotspots[0].get("text") or "")[: (90 if compact else 180)]
    return row


def element_scores(holder: Any) -> dict[str, float]:
    result = getattr(getattr(holder, "state", None), "result", None)
    if result is None:
        return {}
    return {key: float(value.score) for key, value in result.elements.items() if value.score is not None}


def worst_elements(holder: Any, limit: int = 12, *, compact: bool = False) -> list[dict[str, Any]]:
    """The elements with the lowest photo realism (only measured ones), each with its realism row."""
    result = getattr(getattr(holder, "state", None), "result", None)
    if result is None:
        return []
    severity: dict[str, float] = {}
    for spot in result.hotspots:
        key = str(spot.get("element_id"))
        severity[key] = max(severity.get(key, 0.0), float(spot.get("severity") or 0.0))
    rows = [item for item in result.elements.values() if item.score is not None]
    rows.sort(key=lambda item: (-severity.get(item.id, 0.0), item.score, item.id))
    out = []
    for item in rows[: max(0, int(limit))]:
        row = realism_row(holder, item.id, compact=compact) or {}
        out.append({"id": item.id, "type": item.type, **row})
    return out


def hotspot_rows(holder: Any, limit: int = 12, element_ids: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """The worst photo findings (text, measure, signed size, photo name), optionally of some elements only."""
    result = getattr(getattr(holder, "state", None), "result", None)
    if result is None:
        return []
    if element_ids is None:
        pool = list(result.hotspots)
    else:
        wanted = {str(item) for item in element_ids}
        pool = sorted((spot for key in wanted if key in result.elements for spot in result.elements[key].hotspots),
                      key=lambda spot: -float(spot.get("severity") or 0.0))
    rows = []
    for spot in pool[: max(0, int(limit))]:
        rows.append({key: spot.get(key) for key in ("element_id", "type", "view", "measure", "offset_m", "share",
                                                    "confidence", "text") if spot.get(key) is not None})
    return rows


# ---------------------------------------------------------------------------------------------------- overlays
def proposal_geometry(holder: Any, native: Any) -> Any:
    """The camera-frame geometry of ``native`` (the turn's proposal plan / scene) with the review's camera mapping."""
    from samcloud.assistant.visual.realism import load_project_model

    if native is None:
        return holder.state.geometry
    loaded = load_project_model(holder.project, holder.kind, holder.scope, native=native,
                                transform=holder.model.transform)
    return loaded.geometry


def element_views(holder: Any, element_id: str, limit: int = 8) -> list[Any]:
    """The measured views of an element, best first: views with its hotspots (worst first), then by measured pixels and
    edge samples."""
    state = holder.state
    slot = getattr(state, "_slots", {}).get(str(element_id))
    if slot is None:
        return []
    result = state.result
    hot_views: list[str] = []
    if result is not None and str(element_id) in result.elements:
        for spot in result.elements[str(element_id)].hotspots:
            name = str(spot.get("view"))
            if name not in hot_views:
                hot_views.append(name)
    scored = []
    for view in state.views:
        stats = view.stats.get(slot)
        if stats is None or stats.empty:
            continue
        rank = hot_views.index(view.name) if view.name in hot_views else len(hot_views)
        scored.append((rank, -(int(stats.px) + 4 * int(stats.es)), view.name, view))
    scored.sort(key=lambda item: item[:3])
    return [item[3] for item in scored[: max(1, int(limit))]]


def view_by_name(holder: Any, name: str) -> Any:
    state = holder.state
    found = state.view_by_name.get(str(name))
    if found is not None:
        return found
    wanted = str(name).replace("\\", "/").split("/")[-1]
    return next((view for view in state.views if view.name.replace("\\", "/").split("/")[-1] == wanted), None)


def _privacy(project: Any, image_path: Any, rgb: np.ndarray) -> np.ndarray | None:
    from samcloud.assistant.visual import privacy_masks

    return privacy_masks.privacy_image(project, image_path, rgb)  # module attribute: one choke point (tests patch it)


def render_overlay(project: Any, holder: Any, view: Any, geometry: Any, *, element_id: str | None = None,
                   long_side: int = 1568, caption: str = "") -> tuple[bytes | None, str]:
    """(PNG, "") of the model drawn into one full photo (privacy blur FIRST, scene-occluded edges dashed, the element
    boxed in red), or (None, reason) -- a photo without a valid privacy mask is withheld (fail-closed)."""
    import cv2

    from samcloud.assistant.review_profiles import fit_png
    from samcloud.assistant.visual.debug_overlay import draw_projection
    from samcloud.assistant.visual.privacy_masks import WITHHELD_NOTE
    from samcloud.assistant.visual.views import project_geometry

    photo = getattr(getattr(view, "cam", None), "view", None) or view
    image_path = getattr(photo, "image_path", None)
    if image_path is None:
        return None, "no image"
    bgr = read_stored(image_path)
    if bgr is None:
        return None, "image unreadable"
    safe = _privacy(project, image_path, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    del bgr
    if safe is None:
        return None, WITHHELD_NOTE
    projected = project_geometry(geometry, photo, depth=getattr(photo, "depth_path", None))
    drawn = draw_projection(np.asarray(safe), projected, privacy=False)  # already blurred above
    if drawn is None:
        return None, "overlay failed"
    canvas = np.ascontiguousarray(drawn)
    if element_id:
        points = [(sample.u, sample.v) for edge in projected.edges if str(edge.element_id) == str(element_id)
                  for sample in (edge.samples or [])]
        points += [(edge.u0, edge.v0) for edge in projected.edges
                   if str(edge.element_id) == str(element_id) and not edge.samples]
        points += [(edge.u1, edge.v1) for edge in projected.edges
                   if str(edge.element_id) == str(element_id) and not edge.samples]
        if points:
            us = np.array([p[0] for p in points], dtype=np.float64)
            vs = np.array([p[1] for p in points], dtype=np.float64)
            sx = canvas.shape[1] / float(projected.width or canvas.shape[1])
            sy = canvas.shape[0] / float(projected.height or canvas.shape[0])
            pad = 6
            box = (int(max(0, us.min() * sx - pad)), int(max(0, vs.min() * sy - pad)),
                   int(min(canvas.shape[1] - 1, us.max() * sx + pad)), int(min(canvas.shape[0] - 1, vs.max() * sy + pad)))
            cv2.rectangle(canvas, box[:2], box[2:], (255, 0, 0), max(2, canvas.shape[1] // 300))
    text = str(caption or getattr(view, "name", "") or "")[:CAPTION_CHARS]
    if text:
        bar = max(18, canvas.shape[0] // 40)
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], bar), (0, 0, 0), -1)
        cv2.putText(canvas, text, (4, int(bar * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, max(0.35, bar / 40.0),
                    (255, 255, 255), 1, cv2.LINE_AA)
    data = fit_png(canvas, long_side)
    return (data, "") if data else (None, "encoding failed")


def overlay_images(project: Any, holder: Any, element_id: str, geometry: Any, count: int, long_side: int, *,
                   views: list[Any] | None = None) -> tuple[list[bytes], list[str], list[str]]:
    """Up to ``count`` overlay photos of an element (best views first, a withheld photo is skipped): (PNGs, view names,
    withheld view names)."""
    images: list[bytes] = []
    names: list[str] = []
    withheld: list[str] = []
    if count <= 0:
        return images, names, withheld
    candidates = views if views is not None else element_views(holder, element_id, limit=max(4, 3 * count))
    hot = {}
    result = holder.state.result
    if result is not None and element_id in result.elements:
        for spot in result.elements[element_id].hotspots:
            hot.setdefault(str(spot.get("view")), str(spot.get("text") or ""))
    for view in candidates:
        if len(images) >= count:
            break
        caption = hot.get(view.name) or f"{element_id} in {view.name}"
        try:
            data, _reason = render_overlay(project, holder, view, geometry, element_id=element_id, long_side=long_side,
                                          caption=caption)
        except Exception as error:  # noqa: BLE001 - one photo failing only loses that photo
            LOGGER.info("assistant review: overlay of %s failed (%s)", view.name, type(error).__name__)
            data = None
        if data is None:
            withheld.append(view.name)
            continue
        images.append(data)
        names.append(view.name)
    return images, names, withheld


def contact_sheet_images(project: Any, holder: Any, scope: str, *, sheets: int, long_side: int,
                         element_ids: Iterable[str] | None = None) -> tuple[list[bytes], dict[str, Any]]:
    """Contact sheets of the worst hotspots (4 overlays per image, worst first; every tile passed the privacy blur in
    :func:`samcloud.assistant.visual.realism.render_contact_sheets`) as PNGs at ``long_side``."""
    import cv2

    from samcloud.assistant.review_profiles import fit_png
    from samcloud.assistant.visual import realism

    if sheets <= 0:
        return [], {"tiles": 0, "withheld": []}
    out = Path(project) / "reports" / "ai_visual" / realism_scope(holder.kind, scope) / "review_sheets"
    info = realism.render_contact_sheets(project, holder, out, sheets=int(sheets), per_sheet=4,
                                         tile_px=max(256, int(long_side) // 2), privacy=_privacy,
                                         element_ids=element_ids)
    images = []
    for path in info.get("sheets") or []:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        data = fit_png(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), long_side)
        if data:
            images.append(data)
    return images, info


# ---------------------------------------------------------------------------------------------- rerender check
def _element_summary(result: Any, element_id: str) -> dict[str, Any] | None:
    element = None if result is None else result.elements.get(str(element_id))
    if element is None:
        return None
    return {"score": _rounded(element.score, 3), "depth": _rounded(element.depth_score, 3),
            "edges": _rounded(element.edge_score, 3), "silhouette": _rounded(element.silhouette, 3),
            "offset_m": None if element.depth_offset is None else round(float(element.depth_offset.magnitude_m), 3),
            "seen_empty": bool(element.seen_empty)}


def rerender_check(holder: Any, native: Any, element_ids: Iterable[str]) -> dict[str, Any]:
    """Photo realism of the proposal (``native``) against the measured state: the changed elements are measured again
    incrementally (only the views they can be seen in), compared and the state is restored."""
    wanted = [str(item) for item in element_ids if str(item)]
    with LOCK:
        state = holder.state
        old_result = state.result
        old_geometry = state.geometry
        new_geometry = proposal_geometry(holder, native)
        started = time.perf_counter()
        changed = state.update_geometry(new_geometry)
        new_result = state.result
        seconds = time.perf_counter() - started
        if changed:
            state.update_geometry(old_geometry)  # the shared state measures the stored model again
    rows = []
    for element_id in list(dict.fromkeys([*wanted, *sorted(changed)]))[:12]:
        old = _element_summary(old_result, element_id)
        new = _element_summary(new_result, element_id)
        verdict = "unchanged"
        if old is None and new is not None:
            verdict = "new"
        elif old is not None and new is None:
            verdict = "removed / not visible"
        elif old is not None and new is not None and old["score"] is not None and new["score"] is not None:
            delta = float(new["score"]) - float(old["score"])
            verdict = "better" if delta > 0.01 else "worse" if delta < -0.01 else "same"
        rows.append({"id": element_id, "changed": element_id in changed, "before": old, "after": new,
                     "verdict": verdict})

    def headline(result: Any) -> dict[str, Any]:
        if result is None:
            return {}
        return {"realism": _rounded(result.score, 2), "depth": _rounded(result.depth_score, 3),
                "edges": _rounded(result.edge_score, 3), "silhouette": _rounded(result.silhouette_score, 3)}

    return {"changed_elements": sorted(changed), "elements": rows, "headline_before": headline(old_result),
            "headline_after": headline(new_result) if changed else headline(old_result),
            "seconds": round(seconds, 2),
            "note": ("no geometry change of these elements in this turn yet: edit first, then check" if not changed else
                     "after = with this turn's edits; an edit that makes an element worse is taken back after the "
                     "batch (check loop)")}


# ------------------------------------------------------------------------------------------------------ todo list
def parse_todo(text: str) -> list[dict[str, Any]]:
    """The todo list of the visual pass: the ``todo`` field of the REVIEW JSON (``[{id, issue, priority}]``)."""
    from samcloud.assistant.prompts import _review_json

    data = _review_json(text)
    rows = data.get("todo") if isinstance(data, dict) else None
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows or []:
        if isinstance(row, str):
            head, _, issue = row.partition(":")
            row = {"id": head.strip(), "issue": issue.strip()}
        if not isinstance(row, dict) or not str(row.get("id") or "").strip():
            continue
        element_id = str(row["id"]).strip()
        if element_id in seen:
            continue
        seen.add(element_id)
        try:
            priority = int(row.get("priority") or 2)
        except (TypeError, ValueError):
            priority = 2
        out.append({"id": element_id, "issue": " ".join(str(row.get("issue") or "").split())[:200],
                    "priority": max(1, min(TODO_PRIORITY_MAX, priority))})
        if len(out) >= MAX_TODO:
            break
    out.sort(key=lambda item: item["priority"])  # stable: the model's order inside a priority
    return out


def seed_batches(rows: list[dict[str, Any]], todo: list[dict[str, Any]], size: int, kind: str,
                 make_batches: Any) -> tuple[list[list[dict[str, Any]]], int]:
    """Batches with the todo elements first (in todo order, cut in batches of ``size``), then the rest in the normal
    review order; every row lands in exactly one batch.  Returns (batches, number of seeded rows)."""
    by_id = {str(row.get("id")): row for row in rows if row.get("id") is not None}
    seeded = [by_id[item["id"]] for item in todo if item["id"] in by_id]
    seen = {str(row["id"]) for row in seeded}
    rest = [row for row in rows if str(row.get("id")) not in seen]
    size = max(1, int(size))
    first = [seeded[start:start + size] for start in range(0, len(seeded), size)]
    return first + make_batches(rest, size, kind), len(seeded)


# ------------------------------------------------------------------------------------------------- check loop
class RealismCheck:
    """Per-element photo realism of a model for the score guard's check loop (incremental: only the changed
    elements' views are measured again)."""

    def __init__(self, holder: Any, drop: float = 0.03) -> None:
        self.holder = holder
        self.drop = max(0.0, float(drop))
        self.seconds = 0.0

    def scores(self, model: Any) -> dict[str, float]:
        started = time.perf_counter()
        try:
            with LOCK:
                if model is not None:
                    self.holder.update(model)
                return element_scores(self.holder)
        except Exception as error:  # noqa: BLE001 - no realism: the guard judges the checks only
            LOGGER.info("assistant review: realism of the check loop unavailable (%s)", type(error).__name__)
            return {}
        finally:
            self.seconds += time.perf_counter() - started


def overlay_count_for(views: int, share: float, per_sheet: int = 4) -> int:
    """Overlays of the visual pass: about ``share`` of the measured photos (at least one contact sheet)."""
    return max(per_sheet, int(math.ceil(max(0.0, float(share)) * max(0, int(views)))))


__all__ = ["LOCK", "RealismCheck", "contact_sheet_images", "correction", "element_scores", "element_views",
           "holder_for_ctx", "holder_of", "hotspot_rows", "overlay_count_for", "overlay_images", "parse_todo",
           "proposal_geometry", "realism_row", "render_overlay", "rerender_check", "seed_batches", "start_realism",
           "view_by_name", "visual_flow_enabled", "worst_elements"]
