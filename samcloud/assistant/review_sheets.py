# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Comparison sheets of the automatic review: photo | model before | model after | overlay + score delta.

One sheet per (element, view): four tiles of the same photo crop around the element --

1. the photo (privacy blur FIRST, fail-closed: a photo without a valid privacy mask gives no sheet),
2. the model BEFORE the edit drawn alone (light canvas, the element red-boxed),
3. the model AFTER the edit drawn alone,
4. the model after drawn into the blurred photo (the overlay),

and a caption with the element's photo realism before -> after and the delta.  The model gets the sheet as an image of
``rerender_check`` and ``attempt_variant`` (so it sees at once whether a fix fits); every sheet is also stored under
``products/assistant/<scope>/sheets/`` so the user can open it.  At most ``review_sheets_max`` (40) sheets per review
run (:class:`SheetBudget`); the images sent to the model follow the image budget of the turn
(:func:`samcloud.assistant.review_profiles.images_left`).

Rendering reuses the realism projection (:func:`samcloud.assistant.visual.views.project_geometry`) and the overlay
drawing (:func:`samcloud.assistant.visual.debug_overlay.draw_projection`); the privacy choke point is
:func:`samcloud.assistant.review_visual._privacy`.  Nothing here raises into the review.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from samcloud.core.images import read_stored

LOGGER = logging.getLogger(__name__)

SHEETS_DIRNAME = "sheets"
DEFAULT_MAX = 40
TILE_HEIGHT = 360
PAD_PX = 24
CANVAS_RGB = (236, 236, 236)
CAPTION_PX = 26
_LOCK = threading.Lock()
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass
class SheetBudget:
    """The sheets of one review run: folder, cap and what was written."""

    folder: Path
    limit: int = DEFAULT_MAX
    enabled: bool = True
    stamp: str = field(default_factory=lambda: time.strftime("%Y%m%d_%H%M%S"))
    written: list[str] = field(default_factory=list)
    refused: int = 0

    def left(self) -> int:
        return max(0, int(self.limit) - len(self.written)) if self.enabled else 0

    def store(self, element_id: str, data: bytes, label: str = "") -> Path | None:
        """Write one sheet (None when the cap is reached or the folder is not writable)."""
        with _LOCK:
            if self.left() <= 0:
                self.refused += 1
                return None
            number = len(self.written) + 1
            name = f"{self.stamp}_{number:03d}_{_SAFE.sub('_', str(element_id))[:60]}"
            if label:
                name += f"_{_SAFE.sub('_', label)[:24]}"
            path = self.folder / f"{name}.png"
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            except OSError as error:
                LOGGER.info("review sheets: not written (%s)", error)
                return None
            self.written.append(path.name)
            return path

    def report(self) -> dict[str, Any]:
        return {"enabled": bool(self.enabled), "limit": int(self.limit), "written": len(self.written),
                "refused": int(self.refused), "folder": str(self.folder), "files": list(self.written[-10:])}


_RUNS: dict[tuple[str, str], SheetBudget] = {}


def sheets_dir(project: Path | str, scope: str) -> Path:
    from samcloud.assistant.paths import assistant_dir

    return assistant_dir(project, scope) / SHEETS_DIRNAME


def start_run(project: Path | str, scope: str, settings: Any = None) -> SheetBudget:
    """A fresh sheet budget for one review run of ``project`` / ``scope`` (settings ``review_sheets`` /
    ``review_sheets_max``)."""
    budget = SheetBudget(sheets_dir(project, scope), max(0, int(getattr(settings, "review_sheets_max", DEFAULT_MAX)
                                                            if settings is not None else DEFAULT_MAX)),
                         bool(getattr(settings, "review_sheets", True)) if settings is not None else True)
    _RUNS[(str(Path(project)), str(scope))] = budget
    return budget


def budget_for(project: Any, scope: str) -> SheetBudget | None:
    if project is None:
        return None
    key = (str(Path(project)), str(scope))
    found = _RUNS.get(key)
    if found is None:  # a tool call outside a review run (chat, tests): default budget
        found = start_run(project, scope, None)
    return found


# ------------------------------------------------------------------------------------------------------ drawing
def _box(projected: Any, element_id: str, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Pixel box (x0, y0, x1, y1) of the element's projected edges in an image of ``shape`` (h, w)."""
    points = []
    for edge in getattr(projected, "edges", None) or []:
        if str(edge.element_id) != str(element_id):
            continue
        if edge.samples:
            points += [(sample.u, sample.v) for sample in edge.samples]
        else:
            points += [(edge.u0, edge.v0), (edge.u1, edge.v1)]
    if not points:
        return None
    us = np.array([p[0] for p in points], dtype=float)
    vs = np.array([p[1] for p in points], dtype=float)
    sx = shape[1] / float(getattr(projected, "width", 0) or shape[1])
    sy = shape[0] / float(getattr(projected, "height", 0) or shape[0])
    return (int(us.min() * sx), int(vs.min() * sy), int(us.max() * sx), int(vs.max() * sy))


def _union(a: tuple[int, int, int, int] | None, b: tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def crop_box(box: tuple[int, int, int, int] | None, shape: tuple[int, int], pad: int = PAD_PX) -> tuple[int, int, int, int]:
    """The crop around ``box`` (padded, at least 1/4 of the image side, inside the image); the whole image without a
    box."""
    height, width = int(shape[0]), int(shape[1])
    if box is None:
        return 0, 0, width, height
    x0, y0, x1, y1 = box
    grow_x = max(pad, (max(width // 4, x1 - x0) - (x1 - x0)) // 2)
    grow_y = max(pad, (max(height // 4, y1 - y0) - (y1 - y0)) // 2)
    x0, x1 = max(0, x0 - grow_x), min(width, x1 + grow_x)
    y0, y1 = max(0, y0 - grow_y), min(height, y1 + grow_y)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0, 0, width, height
    return int(x0), int(y0), int(x1), int(y1)


def compose_sheet(tiles: list[np.ndarray], labels: list[str], caption: str, tile_height: int = TILE_HEIGHT) -> np.ndarray:
    """The tiles side by side (same height, a label in each), the caption bar on top: one RGB image."""
    import cv2

    resized = []
    for tile, label in zip(tiles, labels):
        tile = np.ascontiguousarray(np.asarray(tile, dtype=np.uint8))
        scale = tile_height / float(max(1, tile.shape[0]))
        width = max(8, int(round(tile.shape[1] * scale)))
        image = cv2.resize(tile, (width, tile_height), interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (0, tile_height - 20), (min(width, 12 + 9 * len(label)), tile_height), (0, 0, 0), -1)
        cv2.putText(image, label, (4, tile_height - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)
        resized.append(image)
        resized.append(np.full((tile_height, 4, 3), 255, dtype=np.uint8))
    body = np.hstack(resized[:-1]) if resized else np.full((tile_height, tile_height, 3), 255, dtype=np.uint8)
    bar = np.zeros((CAPTION_PX, body.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, str(caption)[:160], (6, CAPTION_PX - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA)
    return np.vstack([bar, body])


def score_caption(element_id: str, view_name: str, before: float | None, after: float | None) -> str:
    def fmt(value: float | None) -> str:
        return "-" if value is None else f"{float(value):.2f}"

    delta = "" if before is None or after is None else f" ({float(after) - float(before):+.2f})"
    return f"{element_id} in {view_name}: photo realism {fmt(before)} -> {fmt(after)}{delta}"


def comparison_sheet(project: Any, holder: Any, element_id: str, old_geometry: Any, new_geometry: Any, *,
                     before: float | None = None, after: float | None = None, view: Any = None,
                     long_side: int = 1568) -> tuple[bytes | None, dict[str, Any]]:
    """(PNG, info) of the sheet of one element in its best measured view (or ``view``); (None, {"reason"}) when no
    photo shows it or the privacy mask is missing (fail-closed)."""
    import cv2

    from samcloud.assistant import review_visual
    from samcloud.assistant.review_profiles import fit_png
    from samcloud.assistant.visual.debug_overlay import draw_projection
    from samcloud.assistant.visual.views import project_geometry

    if view is None:
        views = review_visual.element_views(holder, element_id, limit=1)
        if not views:
            return None, {"reason": "no measured photo shows this element"}
        view = views[0]
    photo = getattr(getattr(view, "cam", None), "view", None) or view
    image_path = getattr(photo, "image_path", None)
    if image_path is None:
        return None, {"reason": "no image"}
    bgr = read_stored(image_path)
    if bgr is None:
        return None, {"reason": "image unreadable"}
    safe = review_visual._privacy(project, image_path, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    del bgr
    if safe is None:
        from samcloud.assistant.visual.privacy_masks import WITHHELD_NOTE

        return None, {"reason": WITHHELD_NOTE, "withheld": True}
    safe = np.ascontiguousarray(np.asarray(safe, dtype=np.uint8))
    depth = getattr(photo, "depth_path", None)
    old_projected = project_geometry(old_geometry, photo, depth=depth) if old_geometry is not None else None
    new_projected = project_geometry(new_geometry, photo, depth=depth)
    blank = np.full_like(safe, CANVAS_RGB, dtype=np.uint8)
    before_img = draw_projection(blank.copy(), old_projected, privacy=False) if old_projected is not None else blank
    after_img = draw_projection(blank.copy(), new_projected, privacy=False)
    overlay = draw_projection(safe.copy(), new_projected, privacy=False)  # the photo is already blurred
    if before_img is None or after_img is None or overlay is None:
        return None, {"reason": "overlay failed"}
    shape = safe.shape[:2]
    box = _union(_box(old_projected, element_id, shape) if old_projected is not None else None,
                 _box(new_projected, element_id, shape))
    x0, y0, x1, y1 = crop_box(box, shape)
    tiles = [np.asarray(image)[y0:y1, x0:x1] for image in (safe, before_img, after_img, overlay)]
    if box is not None:
        for tile in tiles[1:]:
            cv2.rectangle(tile, (max(0, box[0] - x0 - 3), max(0, box[1] - y0 - 3)),
                          (min(tile.shape[1] - 1, box[2] - x0 + 3), min(tile.shape[0] - 1, box[3] - y0 + 3)),
                          (255, 0, 0), 2)
    name = str(getattr(view, "name", "") or getattr(photo, "name", "") or "photo")
    caption = score_caption(element_id, name.replace("\\", "/").split("/")[-1], before, after)
    sheet = compose_sheet(tiles, ["photo", "model before", "model after", "overlay"], caption)
    data = fit_png(sheet, long_side)
    if not data:
        return None, {"reason": "encoding failed"}
    return data, {"view": name, "caption": caption, "box": box}


# ---------------------------------------------------------------------------------------------- review hooks
def sheets_for_models(ctx: Any, before_model: Any, after_model: Any, rows: Iterable[dict[str, Any]], *,
                      label: str = "", max_images: int | None = None) -> tuple[list[bytes], list[dict[str, Any]]]:
    """Sheets of the changed elements of ``rows`` (``{"id", "before", "after"}`` with photo scores) between two
    models of the turn: stored (budget of the run) and returned as images while the turn's image budget allows."""
    from samcloud.assistant import review_visual
    from samcloud.assistant.review_profiles import images_left

    images: list[bytes] = []
    notes: list[dict[str, Any]] = []
    holder = review_visual.holder_for_ctx(ctx)
    scope = str(getattr(ctx, "level_id", "") or "")
    budget = budget_for(getattr(ctx, "project", None), scope)
    if holder is None or budget is None or not budget.enabled:
        return images, notes
    allowed, long_side = images_left(ctx)
    if max_images is not None:
        allowed = min(allowed, int(max_images))
    rows = [row for row in rows if isinstance(row, dict) and row.get("id")]
    if not rows or (budget.left() <= 0 and allowed <= 0):
        return images, notes
    try:
        with review_visual.LOCK:
            old_geometry = review_visual.proposal_geometry(holder, before_model)
            new_geometry = review_visual.proposal_geometry(holder, after_model)
    except Exception as error:  # noqa: BLE001 - no sheet, the numbers stay
        LOGGER.info("review sheets: geometry failed (%s)", type(error).__name__)
        return images, notes
    for row in rows[:3]:
        if budget.left() <= 0 and len(images) >= allowed:
            break
        element_id = str(row["id"])
        try:
            data, info = comparison_sheet(getattr(ctx, "project", None), holder, element_id, old_geometry,
                                          new_geometry, before=_score(row.get("before")),
                                          after=_score(row.get("after")), long_side=long_side or 1280)
        except Exception as error:  # noqa: BLE001 - one sheet failing only loses that sheet
            LOGGER.info("review sheets: %s failed (%s)", element_id, type(error).__name__)
            continue
        if data is None:
            notes.append({"id": element_id, "sheet": None, "reason": info.get("reason")})
            continue
        path = budget.store(element_id, data, label)
        notes.append({"id": element_id, "sheet": None if path is None else path.name, "caption": info.get("caption")})
        if len(images) < allowed:
            images.append(data)
    stats = getattr(ctx, "stats", None)
    if isinstance(stats, dict) and images:
        stats["images"] = stats.get("images", 0) + len(images)
        stats["sheets"] = stats.get("sheets", 0) + len(images)
    return images, notes


def _score(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("score")
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


__all__ = ["SheetBudget", "budget_for", "comparison_sheet", "compose_sheet", "crop_box", "score_caption",
           "sheets_dir", "sheets_for_models", "start_run"]
