# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Debug PNGs of a model projected into the project photos (with privacy fail-closed and an occlusion-aware overlay).

The overlay colours model edges by element type, draws the element ids once per element and keeps scene-occluded edges
visible as dashed, faded lines instead of dropping them.  With ``privacy=True`` the picture is filtered through
:func:`samcloud.assistant.visual.privacy_masks.privacy_image` first and ``None`` is returned when no valid mask exists.

The command line writes all pictures and an ``index.json`` to a folder outside the repository by default::

    python -m samcloud.assistant.visual.debug_overlay --project <dir> --views 5 [--out <dir>] \
        [--kind indoor|outdoor] [--scope <id>] [--privacy]

``--out`` inside ``D:\\SAMcloud`` is refused unless it points into ``<project>/reports/ai_visual/``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.assistant.visual.views import (
    STATE_MODEL,
    STATE_SCENE,
    STATE_VISIBLE,
    ProjectedGeometry,
    load_views,
    project_geometry,
    select_views,
)
from samcloud.core.images import read_stored

REPO_ROOT = Path(__file__).resolve().parents[3]

# Stable element-type colours (RGB); cv2 gets the BGR reverse where a picture is drawn.
ELEMENT_COLOURS: dict[str, tuple[int, int, int]] = {
    "wall": (255, 0, 255),
    "opening": (30, 80, 255),
    "window": (30, 80, 255),
    "door": (30, 80, 255),
    "room": (0, 160, 160),
    "floor": (140, 140, 140),
    "ceiling": (140, 140, 140),
    "furniture": (255, 140, 0),
    "kitchen": (255, 140, 0),
    "building": (80, 20, 20),
    "roof": (220, 40, 40),
    "fence": (40, 180, 60),
    "site_wall": (140, 60, 200),
    "pavement": (140, 90, 40),
    "road": (140, 90, 40),
    "terrain": (110, 120, 40),
    "vehicle": (0, 200, 220),
}
FALLBACK_COLOUR = (255, 255, 255)
_COLOUR_ORDER = (
    "site_wall",
    "building",
    "roof",
    "fence",
    "pavement",
    "road",
    "terrain",
    "vehicle",
    "furniture",
    "kitchen",
    "opening",
    "window",
    "door",
    "ceiling",
    "floor",
    "room",
    "wall",
)


def _normalise_type(element_type: Any) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", str(element_type or "").strip().lower())


def _colour_for(element_type: Any) -> tuple[int, int, int]:
    key = _normalise_type(element_type)
    if key in ELEMENT_COLOURS:
        return ELEMENT_COLOURS[key]
    for name in _COLOUR_ORDER:
        if name in key:
            return ELEMENT_COLOURS[name]
    return FALLBACK_COLOUR


def _to_bgr(colour: tuple[int, int, int]) -> tuple[int, int, int]:
    return int(colour[2]), int(colour[1]), int(colour[0])


def _fade(colour: tuple[int, int, int], amount: float = 0.55) -> tuple[int, int, int]:
    return tuple(int(round(value + (255 - value) * amount)) for value in colour)


def _draw_styled(
    canvas: np.ndarray,
    start: tuple[float, float],
    stop: tuple[float, float],
    colour: tuple[int, int, int],
    *,
    dashed: bool,
    thickness: int = 1,
) -> None:
    """Draw a solid or dashed segment (OpenCV has no native dashed line style)."""
    import cv2

    p0 = (int(round(start[0])), int(round(start[1])))
    p1 = (int(round(stop[0])), int(round(stop[1])))
    bgr = _to_bgr(colour)
    if not dashed:
        cv2.line(canvas, p0, p1, bgr, thickness, cv2.LINE_AA)
        return

    length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if length < 1.0:
        cv2.circle(canvas, p0, max(1, thickness), bgr, -1, cv2.LINE_AA)
        return
    dash_on, dash_off = 7.0, 5.0
    distance = 0.0
    ux = (p1[0] - p0[0]) / length
    uy = (p1[1] - p0[1]) / length
    while distance < length:
        end = min(distance + dash_on, length)
        a = (int(round(p0[0] + ux * distance)), int(round(p0[1] + uy * distance)))
        b = (int(round(p0[0] + ux * end)), int(round(p0[1] + uy * end)))
        cv2.line(canvas, a, b, bgr, thickness, cv2.LINE_AA)
        distance += dash_on + dash_off


def _segment_state(first: str, second: str) -> str:
    """Combine the states of two neighbouring samples for the sub-segment between them."""
    if first == second:
        return first
    if STATE_SCENE in (first, second):
        return STATE_SCENE
    if STATE_MODEL in (first, second):
        return STATE_MODEL
    return STATE_VISIBLE


def draw_projection(
    image_rgb: np.ndarray,
    projected: ProjectedGeometry,
    *,
    dashed_for_scene_occluded: bool = True,
    privacy: bool = False,
    project: Path | str | None = None,
    image_path: Path | str | None = None,
) -> np.ndarray | None:
    """Draw a :class:`~samcloud.assistant.visual.views.ProjectedGeometry` on an RGB image.

    Returns a new RGB image, or ``None`` when ``privacy=True`` and the privacy choke point fail-closes.  With
    ``privacy=False`` the privacy module is never called.
    """
    import cv2

    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image_rgb must have shape (height, width, 3)")

    if privacy:
        if project is None or image_path is None:
            return None  # fail closed: a privacy request without a project/image cannot be honoured
        from samcloud.assistant.visual.privacy_masks import privacy_image

        image = privacy_image(project, image_path, image)
        if image is None:
            return None
    image = np.asarray(image)

    canvas = cv2.cvtColor(
        np.ascontiguousarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR
    )
    image_h, image_w = canvas.shape[:2]
    scale_x = image_w / float(projected.width) if projected.width else 1.0
    scale_y = image_h / float(projected.height) if projected.height else 1.0

    def to_image(u: float, v: float) -> tuple[float, float]:
        return float(u) * scale_x, float(v) * scale_y

    labelled: set[str] = set()
    for edge in projected.edges:
        element_id = str(edge.element_id)
        colour = _colour_for(edge.element_type)
        source = edge.samples

        if not source:
            _draw_styled(
                canvas,
                to_image(edge.u0, edge.v0),
                to_image(edge.u1, edge.v1),
                colour,
                dashed=False,
            )
            midpoint = to_image((edge.u0 + edge.u1) * 0.5, (edge.v0 + edge.v1) * 0.5)
        else:
            points = [to_image(sample.u, sample.v) for sample in source]
            for index in range(len(points) - 1):
                state = _segment_state(source[index].state, source[index + 1].state)
                if state == STATE_VISIBLE:
                    _draw_styled(
                        canvas, points[index], points[index + 1], colour, dashed=False
                    )
                elif state == STATE_MODEL:
                    _draw_styled(
                        canvas,
                        points[index],
                        points[index + 1],
                        _fade(colour),
                        dashed=True,
                    )
                else:  # STATE_SCENE
                    _draw_styled(
                        canvas,
                        points[index],
                        points[index + 1],
                        _fade(colour),
                        dashed=bool(dashed_for_scene_occluded),
                    )
            midpoint = to_image(
                (source[0].u + source[-1].u) * 0.5,
                (source[0].v + source[-1].v) * 0.5,
            )

        if element_id and element_id not in labelled:
            labelled.add(element_id)
            cv2.putText(
                canvas,
                element_id,
                (int(round(midpoint[0])), int(round(midpoint[1]))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                _to_bgr(colour),
                1,
                cv2.LINE_AA,
            )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------------------------------------------------ command line
def _safe_view_name(name: Any) -> str:
    text = str(name).replace("\\", "/").replace("/", "_")
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._-") or "view"
    if not text.lower().endswith(".png"):
        text += ".png"
    return text


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def _out_is_allowed(output: Path, project: Path) -> tuple[bool, str]:
    try:
        resolved = output.resolve()
        repo = REPO_ROOT.resolve()
    except OSError:
        return True, ""
    if not resolved.is_relative_to(repo):
        return True, ""
    allowed = (project / "reports" / "ai_visual").resolve()
    if resolved.is_relative_to(allowed):
        return True, ""
    return False, (
        f"--out {output} is inside the repository ({repo}); only {allowed} is allowed there"
    )


def _plan_model_exists(project: Path) -> bool:
    for pattern in (
        "products/dxf/*/ortho/plan_model.json",
        "products/bim/*/plan_model.json",
    ):
        try:
            if next(iter(project.glob(pattern)), None) is not None:
                return True
        except OSError:
            continue
    return False


def _determine_kind(project: Path, explicit: str | None) -> str:
    if explicit in ("indoor", "outdoor"):
        return explicit
    return "indoor" if _plan_model_exists(project) else "outdoor"


def _default_scope(project: Path) -> str:
    try:
        for path in sorted(project.glob("products/dxf/*/ortho/plan_model.json")):
            return path.parent.parent.name
    except OSError:
        pass
    return "site"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m samcloud.assistant.visual.debug_overlay",
        description="Project the project model into photos and save debug overlays.",
    )
    parser.add_argument("--project", required=True, type=Path, help="project folder")
    parser.add_argument(
        "--views",
        type=int,
        default=5,
        help="number of views to select / render (default 5)",
    )
    parser.add_argument("--out", type=Path, default=None, help="output folder")
    parser.add_argument("--kind", choices=("indoor", "outdoor"), default=None)
    parser.add_argument("--scope", default=None, help="level id / site scope")
    parser.add_argument(
        "--privacy", action="store_true", help="apply the privacy mask (fail-closed)"
    )
    args = parser.parse_args(argv)

    project = Path(args.project)
    if not project.is_dir():
        print(f"ERROR: project folder not found: {project}", file=sys.stderr)
        return 2

    output = (
        Path(args.out)
        if args.out is not None
        else Path(tempfile.gettempdir()) / "p1b0_debug"
    )
    allowed, reason = _out_is_allowed(output, project)
    if not allowed:
        print(f"ERROR: {reason}", file=sys.stderr)
        return 2

    kind = _determine_kind(project, args.kind)
    scope = str(args.scope) if args.scope is not None else _default_scope(project)
    try:
        output.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(f"ERROR: cannot create output folder {output}: {error}", file=sys.stderr)
        return 2

    skipped: list[dict[str, str]] = []

    geometry = None
    try:
        from samcloud.assistant.visual.model_geometry import build_model_geometry

        geometry = build_model_geometry(project, kind, scope=scope)
    except Exception as error:  # noqa: BLE001 - report and keep going with a note
        print(
            f"warning: model geometry unavailable ({type(error).__name__}: {error})",
            file=sys.stderr,
        )

    try:
        all_views = load_views(project, kind)
    except Exception as error:  # noqa: BLE001 - a broken project must not crash the debug tool
        print(
            f"warning: views unavailable ({type(error).__name__}: {error})",
            file=sys.stderr,
        )
        all_views = []

    # Only views with both an original image and a depth map can be rendered and checked for scene occlusion.
    selectable = [
        view
        for view in all_views
        if view.image_path is not None and view.depth_path is not None
    ]
    selected = select_views(selectable, kind, target=args.views, geometry=geometry)
    if not all_views:
        print("warning: no registered views found", file=sys.stderr)
    if geometry is None:
        for view in selected:
            skipped.append({"name": str(view.name), "reason": "geometry unavailable"})

    import cv2

    from samcloud.tools.class_audit import cameras

    entries: list[dict[str, Any]] = []
    if geometry is not None:
        for view in selected:
            started = time.perf_counter()
            cache_seconds = 0.0
            cache_note = ""
            try:
                from samcloud.assistant.visual.visual_cache import load_working_raster

                cache_started = time.perf_counter()
                raster = load_working_raster(project, view)
                cache_seconds = time.perf_counter() - cache_started
                if raster is None:
                    cache_note = "working raster unavailable"
            except Exception as error:  # noqa: BLE001 - the raster is optional for the projection
                cache_note = f"working raster unavailable ({type(error).__name__})"

            if view.image_path is None:
                skipped.append({"name": str(view.name), "reason": "image missing"})
                continue
            try:
                image = read_stored(view.image_path)
            except Exception as error:  # noqa: BLE001
                skipped.append(
                    {
                        "name": str(view.name),
                        "reason": f"image unreadable ({type(error).__name__})",
                    }
                )
                continue
            if image is None:
                skipped.append({"name": str(view.name), "reason": "image unreadable"})
                continue
            if image.shape[1] != view.width or image.shape[0] != view.height:
                image = cv2.resize(
                    image,
                    (int(view.width), int(view.height)),
                    interpolation=cv2.INTER_AREA,
                )
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            depth = cameras.read_depth(view.depth_path)
            if depth is None:
                skipped.append({"name": str(view.name), "reason": "depth missing"})
                continue
            projection_started = time.perf_counter()
            try:
                projected = project_geometry(geometry, view, depth=depth)
            except Exception as error:  # noqa: BLE001
                skipped.append(
                    {
                        "name": str(view.name),
                        "reason": f"projection failed ({type(error).__name__}: {error})",
                    }
                )
                continue
            projection_seconds = time.perf_counter() - projection_started

            try:
                drawn = draw_projection(
                    image_rgb,
                    projected,
                    privacy=bool(args.privacy),
                    project=project,
                    image_path=view.image_path,
                )
            except Exception as error:  # noqa: BLE001
                skipped.append(
                    {
                        "name": str(view.name),
                        "reason": f"draw failed ({type(error).__name__}: {error})",
                    }
                )
                continue
            if drawn is None:
                skipped.append(
                    {
                        "name": str(view.name),
                        "reason": "privacy mask missing (fail-closed)",
                    }
                )
                continue

            filename = _safe_view_name(view.name)
            destination = output / filename
            try:
                written = cv2.imwrite(
                    str(destination), cv2.cvtColor(drawn, cv2.COLOR_RGB2BGR)
                )
            except Exception as error:  # noqa: BLE001
                written = False
                write_error = f"{type(error).__name__}: {error}"
            else:
                write_error = "could not write the PNG"
            if not written:
                skipped.append({"name": str(view.name), "reason": write_error})
                continue

            total_seconds = time.perf_counter() - started
            entry: dict[str, Any] = {
                "name": str(view.name),
                "image": filename,
                "cache_s": round(cache_seconds, 4),
                "projection_s": round(projection_seconds, 4),
                "total_s": round(total_seconds, 4),
                "faces": int(getattr(projected, "face_count", 0)),
                "edges": len(projected.edges),
                "selected_px": int(np.count_nonzero(projected.element_buffer >= 0)),
            }
            if cache_note:
                entry["note"] = cache_note
            entries.append(entry)
            print(
                f"{view.name}: cache {cache_seconds:.2f}s projection {projection_seconds:.2f}s"
            )

    index = {
        "project": str(project),
        "kind": kind,
        "scope": scope,
        "selected_total": len(selected),
        "registered_total": len(all_views),
        "selectable_total": len(selectable),
        "views": entries,
        "skipped": skipped,
    }
    try:
        _write_json(output / "index.json", index)
    except OSError as error:
        print(f"warning: could not write index.json: {error}", file=sys.stderr)

    print(
        f"wrote {len(entries)} picture(s) and index.json to {output}"
        f" (kind={kind}, scope={scope}, selected={len(selected)}/{len(selectable)}"
        f" of {len(all_views)} registered)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
