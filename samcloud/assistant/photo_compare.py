# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Model-versus-photo comparison per element ("photo agreement") on top of the photo realism measurement.

The measurement itself is :mod:`samcloud.assistant.visual.realism` (the model projected into the known capture cameras:
depth agreement, direction-matched edge alignment, silhouette against the SAM labels, multi-view offset consensus).
This module turns it into what a comparison loop needs:

* :func:`element_row`: per element the photo agreement (0..100), the part scores, the offset in cm (plan frame
  ``move_m``, multi-view consensus) and the same offset in photo pixels (projected into the element's best photos);
* :func:`compare`: measure the turn's proposal for some elements (incremental, the shared state is restored), compared
  with the previous comparison of the same elements (``memory``: better / worse / same), plus the camera-frame geometry
  for the overlays (:func:`samcloud.assistant.review_visual.overlay_images`, privacy blur fail-closed);
* :func:`agreement_summary` / :func:`write_summary`: the aggregate of a result (mean agreement, share of elements on
  the photo, median offset, worst elements) in ``reports/photo_agreement_<scope>.json`` for the review report and the
  processing protocol;
* :func:`main`: the comparison as a CLI (overlays + JSON to a folder, read only on the project).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

LOGGER = logging.getLogger(__name__)

AGREE_SCORE = 0.70  # element realism score (0..1) from which the model counts as matching its photos
AGREE_OFFSET_M = 0.04  # = RealismSettings.min_offset_m: smaller measured offsets are "on the photo"
PX_VIEWS = 4  # photos the pixel offset is measured in (median)
WORST = 8


def _offset(element: Any) -> tuple[Any, str]:
    """The more trustworthy offset of an element: one with multi-view consensus (edges first), else the larger one."""
    candidates = [(element.edge_offset, "edges"), (element.depth_offset, "depth")]
    candidates = [(item, name) for item, name in candidates if item is not None]
    if not candidates:
        return None, ""
    agreed = [pair for pair in candidates if pair[0].consensus]
    return (agreed or sorted(candidates, key=lambda pair: -float(pair[0].magnitude_m)))[0]


def _centre(geometry: Any, element_id: str) -> np.ndarray | None:
    index = getattr(geometry, "element_index", {}).get(str(element_id))
    if index is None:
        return None
    if index.face_stop > index.face_start:
        return np.asarray(geometry.faces[index.face_start:index.face_stop], float).reshape(-1, 3).mean(axis=0)
    if index.edge_stop > index.edge_start:
        return np.asarray(geometry.edges[index.edge_start:index.edge_stop], float).reshape(-1, 3).mean(axis=0)
    return None


def offset_px(holder: Any, element_id: str, vector_m: Iterable[float]) -> float | None:
    """Median length in photo pixels of a camera-frame offset (metres) at the element, over its best photos."""
    from samcloud.assistant.review_visual import element_views

    state = holder.state
    centre = _centre(state.geometry, element_id)
    if centre is None:
        return None
    end = centre + np.asarray(list(vector_m), float) / max(float(state.mpu), 1e-12)
    lengths = []
    for view in element_views(holder, element_id, limit=PX_VIEWS):
        cam = view.cam
        a, b = cam.R @ centre + cam.t, cam.R @ end + cam.t
        if a[2] <= 1e-3 or b[2] <= 1e-3:
            continue
        ua = np.array([cam.fx * a[0] / a[2] + cam.cx, cam.fy * a[1] / a[2] + cam.cy])
        ub = np.array([cam.fx * b[0] / b[2] + cam.cx, cam.fy * b[1] / b[2] + cam.cy])
        lengths.append(float(np.linalg.norm(ub - ua)))
    return round(float(np.median(lengths)), 1) if lengths else None


def element_row(holder: Any, element_id: str) -> dict[str, Any] | None:
    """Photo agreement of one measured element (None when no measured photo shows it)."""
    from samcloud.assistant.review_visual import correction

    result = holder.state.result
    element = None if result is None else result.elements.get(str(element_id))
    if element is None or element.score is None:
        return None

    def r(value: Any, digits: int = 3) -> Any:
        return None if value is None else round(float(value), digits)

    row: dict[str, Any] = {"id": str(element_id), "type": element.type, "agreement": r(100.0 * element.score, 1),
                           "depth": r(element.depth_score), "edges": r(element.edge_score),
                           "silhouette": r(element.silhouette), "photos": int(element.views)}
    offset, source = _offset(element)
    if offset is not None:
        magnitude = float(offset.magnitude_m)
        row.update(offset_cm=round(100.0 * magnitude, 1), offset_from=source, consensus=bool(offset.consensus),
                   offset_px=offset_px(holder, element_id, offset.vector_m))
        move = correction(holder, offset)
        if move and move.get("move_m") is not None:
            row["move_m"] = move["move_m"]
    on_photo = element.score >= AGREE_SCORE and (offset is None or not offset.consensus or offset.magnitude_m < AGREE_OFFSET_M)
    row["on_photo"] = bool(on_photo)
    if element.seen_empty:
        row["seen_empty"] = f"the camera sees through it in {int(element.seen_empty_views)} photos"
    return row


def agreement_summary(holder: Any, limit: int = WORST) -> dict[str, Any]:
    """Aggregate photo agreement of the measured elements (mean, share on the photo, median offset, worst ones)."""
    result = holder.state.result
    rows = [] if result is None else [element_row(holder, key) for key in sorted(result.elements)]
    rows = [row for row in rows if row is not None]
    if not rows:
        return {"elements": 0}
    offsets = [row["offset_cm"] for row in rows if row.get("consensus")]
    worst = sorted(rows, key=lambda row: (row["agreement"], row["id"]))[: max(0, int(limit))]
    return {"elements": len(rows), "agreement": round(float(np.mean([row["agreement"] for row in rows])), 1),
            "on_photo_share": round(sum(row["on_photo"] for row in rows) / len(rows), 3),
            "median_offset_cm": round(float(np.median(offsets)), 1) if offsets else None,
            "realism_photo": None if result.score is None else round(float(result.score), 1),
            "worst": [{key: row.get(key) for key in ("id", "type", "agreement", "offset_cm", "offset_px", "consensus")}
                      for row in worst]}


def compare(holder: Any, native: Any, element_ids: Iterable[str], memory: dict[str, float] | None = None
            ) -> tuple[dict[str, Any], Any]:
    """(payload, camera-frame geometry of ``native``): the photo agreement of the elements in the proposal ``native``,
    each against its previous comparison in ``memory`` (updated); the shared realism state is restored afterwards."""
    from samcloud.assistant import review_visual

    wanted = list(dict.fromkeys(str(item) for item in element_ids if str(item)))
    memory = memory if memory is not None else {}
    with review_visual.LOCK:
        state = holder.state
        old_geometry = state.geometry
        changed: set[str] = set()
        try:
            geometry = review_visual.proposal_geometry(holder, native)
            changed = state.update_geometry(geometry)
            rows = [element_row(holder, key) or {"id": key, "agreement": None, "note": "no measured photo shows it"}
                    for key in wanted]
            headline = agreement_summary(holder, limit=3)
        finally:
            if state.geometry is not old_geometry:  # also undoes a partly applied update
                state.update_geometry(old_geometry)
    for row in rows:
        previous = memory.get(row["id"])
        if previous is not None and row.get("agreement") is not None:
            delta = float(row["agreement"]) - float(previous)
            row["before"] = previous
            row["change"] = round(delta, 1)
            row["verdict"] = "better" if delta > 1.0 else "worse" if delta < -1.0 else "same"
        if row.get("agreement") is not None:
            memory[row["id"]] = float(row["agreement"])
    payload = {"elements": rows, "headline": headline, "edited_in_this_turn": sorted(set(changed) & set(wanted)),
               "note": "agreement 0..100 = depth + edges + silhouette against the photos; offset_cm / offset_px = model "
                       "minus photo, move_m = where to move it (plan frame); compare again after an edit"}
    return payload, geometry


_OWN: dict[tuple[str, str, str], Any] = {}  # the comparison's own state where the review has none (one project)


def holder_for(project: Path | str, kind: str, scope: str) -> Any:
    """The review's realism state, else the comparison's own one, built once WITHOUT registering it (a project without
    depth maps is measured on edges + silhouettes here, but the review guards / scorecard never see that state)."""
    from samcloud.assistant import review_visual
    from samcloud.assistant.visual import realism

    holder = review_visual.holder_of(project, scope, kind)
    if holder is not None and holder.state.views:  # the review's state may be empty (no depth maps, setting off)
        return holder
    kind = "outdoor" if str(kind) == "outdoor" else "indoor"
    key = (str(Path(project).resolve()).lower(), kind, review_visual.realism_scope(kind, scope))
    if key not in _OWN:
        built = realism.build_state(project, kind, key[2], allow_depthless=True)
        _OWN.clear()
        _OWN[key] = built if built.state.views else None
    return _OWN[key]


def summary_path(project: Path | str, scope: str) -> Path:
    return Path(project) / "reports" / f"photo_agreement_{re.sub(r'[^\w.-]', '_', str(scope or 'site'))}.json"


def write_summary(holder: Any, scope: str, project: Path | str | None = None) -> Path | None:
    """``reports/photo_agreement_<scope>.json``: the aggregate and every measured element (compact). Never raises."""
    try:
        result = holder.state.result
        rows = [element_row(holder, key) for key in sorted(result.elements)] if result is not None else []
        data = {"scope": str(scope), "depth": bool(getattr(holder, "depth", True)), **agreement_summary(holder),
                "elements_rows": [{key: row.get(key) for key in ("id", "type", "agreement", "offset_cm", "offset_px",
                                                                 "consensus", "on_photo")} for row in rows if row]}
        path = summary_path(project if project is not None else holder.project, scope)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        return path
    except Exception as error:  # noqa: BLE001 - informative only
        LOGGER.info("photo agreement summary not written (%s: %s)", type(error).__name__, error)
        return None


def main(argv: list[str] | None = None) -> int:
    """Measure a project (read only) and write the comparison of some elements + their overlays to ``--out``."""
    from samcloud.assistant import review_visual
    from samcloud.assistant.visual import realism
    from samcloud.assistant.visual.model_geometry import load_plan, load_scene

    parser = argparse.ArgumentParser(description="Model vs photo comparison per element (photo agreement)")
    parser.add_argument("--project", required=True, help="project with the photos, poses and depth maps (read only)")
    parser.add_argument("--model-project", default=None, help="project to read the plan / scene from (default: --project)")
    parser.add_argument("--kind", choices=["indoor", "outdoor"], required=True)
    parser.add_argument("--scope", default=None)
    parser.add_argument("--elements", default="", help="comma-separated ids (default: the worst ones)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--images", type=int, default=2, help="overlays per element (privacy-blurred)")
    args = parser.parse_args(argv)
    scope = args.scope or ("site" if args.kind == "outdoor" else "level_1")
    source = Path(args.model_project or args.project)
    native = load_plan(source, scope) if args.kind == "indoor" else load_scene(source, scope)
    holder = realism.build_state(args.project, args.kind, scope, native=native, allow_depthless=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = [item.strip() for item in args.elements.split(",") if item.strip()] or \
        [row["id"] for row in agreement_summary(holder).get("worst", [])[:4]]
    payload, geometry = compare(holder, holder.model.native, ids)
    payload["summary"] = {"depth": holder.depth, **agreement_summary(holder)}
    for element_id in ids:
        images, names, withheld = review_visual.overlay_images(Path(args.project), holder, element_id, geometry,
                                                               max(0, int(args.images)), 1568)
        for data, name in zip(images, names):
            (out / f"{re.sub(r'[^\w.-]', '_', element_id)}_{re.sub(r'[^\w.-]', '_', name)}.png").write_bytes(data)
        payload.setdefault("overlays", {})[element_id] = {"written": names, "withheld": withheld}
    (out / "photo_compare.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"elements": payload["elements"], "summary": {k: v for k, v in payload["summary"].items() if k != "worst"}},
                     ensure_ascii=False))
    return 0


__all__ = ["AGREE_OFFSET_M", "AGREE_SCORE", "agreement_summary", "compare", "element_row", "holder_for", "main", "offset_px",
           "summary_path", "write_summary"]

if __name__ == "__main__":
    raise SystemExit(main())
