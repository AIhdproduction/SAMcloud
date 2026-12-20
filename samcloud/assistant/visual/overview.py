# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Whole-scene overview pictures of a project for the AI review (no photo overlay yet).

The reviewer otherwise sees only per-object crops and dossier boxes.  This module renders, per project scope, a small set
of PNGs into ``<project>/reports/ai_visual/<scope>/overview/`` plus an ``index.json`` that says what each picture shows:

Indoor (plan model + the classified cloud of the storey)
    * ``storey_top.png`` - classified points (class colours) with the model linework: walls, openings, furniture /
      kitchen boxes, room names + areas and element ids;
    * ``cut_090.png`` / ``cut_150.png`` - horizontal cuts 0.90 m / 1.50 m above the floor (points in a +-0.05 m slab)
      with the model footprint;
    * ``room_<id>.png`` - one vertical cut per room through its long axis (points within +-0.10 m) with the model
      elements the plane cuts (walls, furniture) and the ceiling height;
    * ``axo.png`` - axonometric view of the cloud with the model boxes (:mod:`samcloud.tools.class_audit.render`).

Outdoor / drone (site scene + classified cloud, local metres as the dossiers use)
    * ``site_top.png`` - site overview: buildings (footprint + id), roads / pavement / terrain boundaries, fences,
      trees, curbs, manholes and labels;
    * ``building_<id>_roof.png`` - roof top view (DSM-coloured points + roof edges + beams);
    * ``building_<id>_facade_<n>.png`` - one orthographic elevation per main facade plane (wall points + modelled
      windows / doors rectangles + footprint / eaves line).

No photos are projected here; rectified facade photos arrive later and must go through the privacy choke point.

Pictures are at most :data:`MAX_SIDE_PX` pixels on the long side (PNG).  The results are cached by a content hash of the
inputs (plan / scene file stamp, cloud file stamp and the model item signatures); a second call with unchanged inputs
returns the existing index without rendering (:func:`build_overview` -> ``cached`` True).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

OVERVIEW_VERSION = "1"
OVERVIEW_DIRECTORY = ("reports", "ai_visual")
OVERVIEW_SUBDIR = "overview"
INDEX_NAME = "index.json"

MAX_SIDE_PX = 1400
DPI = 100
MAX_SCATTER_POINTS = 180_000
MAX_AXO_POINTS = 400_000
SLAB_HALF_M = 0.05
ROOM_SECTION_HALF_M = 0.10
FACADE_BAND_M = 0.35

MAGENTA = (0.85, 0.0, 0.85)
DXF_BLUE = (0.05, 0.25, 0.95)
LINE_ORANGE = (1.0, 0.5, 0.0)
MODEL_BLACK = (0.1, 0.1, 0.1)
ROOM_GREY = (0.45, 0.45, 0.45)
PAVEMENT_GREEN = (0.35, 0.55, 0.30)
ROOF_LINE = (0.55, 0.0, 0.0)

# Outdoor LAS codes that the environment chain uses for standing objects / vehicles (fill_under_objects).  They are
# drawn like the other points; only named in the index so the model knows vehicles may be point clusters.
VEHICLE_CODES = (91, 151, 180)


# ----------------------------------------------------------------------------------------------------------- helpers
def overview_dir(project: Path | str, scope: str) -> Path:
    """Folder of the overview pictures of one scope (``<project>/reports/ai_visual/<scope>/overview``)."""
    return Path(project).joinpath(*OVERVIEW_DIRECTORY, str(scope), OVERVIEW_SUBDIR)


def _index_path(project: Path | str, scope: str) -> Path:
    return overview_dir(project, scope) / INDEX_NAME


def _read_index(project: Path | str, scope: str) -> dict[str, Any] | None:
    try:
        data = json.loads(_index_path(project, scope).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_index(project: Path | str, scope: str, index: dict[str, Any]) -> None:
    path = _index_path(project, scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(index, indent=1, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _safe_name(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._-")
    return text[:64] or "item"


def _file_stamp(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        stat = Path(path).stat()
    except OSError:
        return ""
    return f"{Path(path).name}:{stat.st_mtime_ns}:{stat.st_size}"


def _subsample(
    xyz: np.ndarray, codes: np.ndarray, limit: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(xyz) <= limit:
        return xyz, codes
    index = np.random.default_rng(0).choice(len(xyz), limit, replace=False)
    return xyz[index], codes[index]


def _subsample_with(
    xyz: np.ndarray, codes: np.ndarray, extra: np.ndarray, limit: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`_subsample` that keeps a per-point array (e.g. the facade coordinate) aligned with the points."""
    if len(xyz) <= limit:
        return xyz, codes, extra
    index = np.random.default_rng(0).choice(len(xyz), limit, replace=False)
    return xyz[index], codes[index], np.asarray(extra)[index]


def _point_colours(adapter: Any, codes: np.ndarray) -> np.ndarray:
    """(N, 3) float RGB of the class codes, from a lookup table (codes are small uint8 / int64 LAS codes)."""
    table = np.empty((256, 3), dtype=float)
    for code in range(256):
        table[code] = adapter.colour(code)
    index = np.clip(np.asarray(codes, dtype=np.int64), 0, 255)
    return table[index]


def _geom_coords(geometry: Any) -> np.ndarray:
    """Flat (N, 2) coordinates of a shapely geometry (used for the room-cut intersection with the model)."""
    try:
        if geometry is None or geometry.is_empty:
            return np.zeros((0, 2))
        kind = geometry.geom_type
        if kind == "Point":
            return np.asarray([[geometry.x, geometry.y]])
        if kind == "Polygon":
            return np.asarray(geometry.exterior.coords, dtype=float)
        if kind in (
            "MultiPoint",
            "MultiLineString",
            "GeometryCollection",
            "MultiPolygon",
        ):
            parts = [_geom_coords(part) for part in getattr(geometry, "geoms", [])]
            return np.vstack(parts) if parts else np.zeros((0, 2))
        return np.asarray(geometry.coords, dtype=float)
    except Exception:  # noqa: BLE001 - a broken intersection just adds no line
        return np.zeros((0, 2))


def _matplotlib() -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure

    return matplotlib, Figure


def _figure(
    extent_w: float, extent_h: float, max_px: int = MAX_SIDE_PX
) -> tuple[Any, Any]:
    """A figure whose long pixel side is at most ``max_px`` (keeps the data aspect)."""
    _, Figure = _matplotlib()
    width, height = max(float(extent_w), 1e-6), max(float(extent_h), 1e-6)
    if width >= height:
        width_px, height_px = max_px, max(200, int(round(max_px * height / width)))
    else:
        height_px, width_px = max_px, max(200, int(round(max_px * width / height)))
    figure = Figure(figsize=(width_px / DPI, height_px / DPI), dpi=DPI)
    axes = figure.add_axes((0.06, 0.08, 0.91, 0.86))
    return figure, axes


def _save_figure(figure: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="png", dpi=DPI)
    try:
        figure.clear()
    except Exception:  # noqa: BLE001 - clearing is cosmetic
        pass


def _plot_ring(axes: Any, ring: np.ndarray, **kwargs: Any) -> None:
    try:
        points = np.asarray(ring, dtype=float).reshape(-1, 2)
    except (TypeError, ValueError):
        return
    if len(points) < 2:
        return
    closed = np.vstack([points, points[:1]])
    axes.plot(closed[:, 0], closed[:, 1], **kwargs)


def _representative(item: Any) -> tuple[float, float] | None:
    try:
        point = item.polygon().representative_point()
        return float(point.x), float(point.y)
    except Exception:  # noqa: BLE001 - labels are optional
        ring = np.asarray(item.ring, dtype=float).reshape(-1, 2)
        return (
            (float(ring[:, 0].mean()), float(ring[:, 1].mean())) if len(ring) else None
        )


def _area(item: Any) -> float | None:
    try:
        return float(item.polygon().area)
    except Exception:  # noqa: BLE001 - area is informative only
        return None


# ----------------------------------------------------------------------------------------------------------- adapter
def _load_model(project: Path, scope: str, kind: str) -> Any:
    if str(kind) == "outdoor":
        from samcloud.assistant.domains.outdoor import OutdoorDomain

        return OutdoorDomain(project, scope, mode="outdoor").load_base()
    from samcloud.bim.plan_model import load_plan_model
    from samcloud.assistant.paths import plan_model_path

    return load_plan_model(plan_model_path(project, scope))


def _adapter(project: Path, scope: str, kind: str, model: Any, cloud: Any) -> Any:
    from samcloud.assistant.dossier import adapter_for

    return adapter_for(project, scope, kind, model, cloud=cloud)


def _model_signature(adapter: Any) -> str:
    rows = [[item.id, item.kind, item.signature] for item in adapter.items()]
    return hashlib.sha1(
        json.dumps(rows, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]


def _input_key(project: Path, scope: str, kind: str, adapter: Any) -> str:
    parts: list[Any] = [
        OVERVIEW_VERSION,
        str(kind),
        str(scope),
        _model_signature(adapter),
        adapter.cloud_stamp(),
    ]
    try:
        if str(kind) == "outdoor":
            from samcloud.assistant.domains.outdoor_scene import (
                cache_dir,
                raw_model_path,
                scene_pickle_path,
            )

            cache = cache_dir(project)
            parts += [
                _file_stamp(scene_pickle_path(project)),
                _file_stamp(raw_model_path(project, scope)),
                _file_stamp(cache / "semantics.pkl"),
                _file_stamp(cache / "load.pkl"),
            ]
        else:
            from samcloud.assistant.paths import classified_ply_path, plan_model_path

            parts += [
                _file_stamp(plan_model_path(project, scope)),
                _file_stamp(classified_ply_path(project)),
            ]
    except Exception as error:  # noqa: BLE001 - a missing source file is already part of the missing signature
        LOGGER.info("overview: input stamps incomplete (%s)", type(error).__name__)
    return hashlib.sha1(
        json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _cloud_bounds(adapter: Any) -> tuple[float, float, float, float]:
    """Plan / site bounds (metres) of the cloud, else of the model items (padded a little)."""
    cloud = adapter.cloud
    if cloud is not None and len(getattr(cloud, "xyz", ())):
        xyz = np.asarray(cloud.xyz, dtype=float)
        if str(adapter.kind) == "indoor":
            upm = float(getattr(adapter, "upm", 1.0) or 1.0)
            x, y = xyz[:, 0] / upm, xyz[:, 1] / upm
        else:
            x, y = xyz[:, 0], xyz[:, 1]
        if np.isfinite(x).any() and np.isfinite(y).any():
            x0, x1 = float(np.nanmin(x)), float(np.nanmax(x))
            y0, y1 = float(np.nanmin(y)), float(np.nanmax(y))
            pad = 0.3
            return x0 - pad, x1 + pad, y0 - pad, y1 + pad
    rings = [
        np.asarray(item.ring, dtype=float).reshape(-1, 2)
        for item in adapter.items()
        if len(item.ring)
    ]
    if not rings:
        return -1.0, 1.0, -1.0, 1.0
    xy = np.vstack(rings)
    return (
        float(xy[:, 0].min()) - 0.3,
        float(xy[:, 0].max()) + 0.3,
        float(xy[:, 1].min()) - 0.3,
        float(xy[:, 1].max()) + 0.3,
    )


# ------------------------------------------------------------------------------------------------ plan linework
def _draw_plan(axes: Any, items: list[Any], *, labels: bool = True) -> None:
    """Model linework of the indoor plan: rooms, walls, openings, furniture, ceiling objects, element ids."""
    from matplotlib.patches import Polygon as MplPolygon

    for item in items:
        ring = np.asarray(item.ring, dtype=float).reshape(-1, 2)
        kind = str(item.kind)
        if kind == "room":
            _plot_ring(axes, ring, color=ROOM_GREY, linewidth=0.8, linestyle="-")
            if labels:
                point = _representative(item)
                area = _area(item)
                if point is not None:
                    text = str(item.label or item.id)
                    if area is not None:
                        text += f"  {area:.1f} m2"
                    axes.text(
                        point[0],
                        point[1],
                        text,
                        fontsize=5.0,
                        color=(0.15, 0.15, 0.15),
                        ha="center",
                        va="center",
                    )
        elif kind == "wall":
            _plot_ring(axes, ring, color=MAGENTA, linewidth=1.1)
            if labels:
                point = _representative(item)
                if point is not None:
                    axes.text(
                        point[0], point[1], str(item.id), fontsize=4.2, color=MAGENTA
                    )
        elif kind == "opening":
            _plot_ring(axes, ring, color=DXF_BLUE, linewidth=0.9)
            if labels:
                point = _representative(item)
                if point is not None:
                    axes.text(
                        point[0], point[1], str(item.id), fontsize=4.0, color=DXF_BLUE
                    )
        elif kind == "furniture":
            _plot_ring(axes, ring, color=LINE_ORANGE, linewidth=0.8)
            if labels and len(ring) >= 3:
                axes.add_patch(
                    MplPolygon(
                        ring,
                        closed=True,
                        fill=False,
                        edgecolor=LINE_ORANGE,
                        linewidth=0.6,
                    )
                )
                point = _representative(item)
                if point is not None:
                    axes.text(
                        point[0],
                        point[1],
                        str(item.id),
                        fontsize=3.8,
                        color=(0.55, 0.30, 0.0),
                    )
        elif kind == "ceiling_object":
            _plot_ring(
                axes, ring, color=(0.35, 0.35, 0.35), linewidth=0.6, linestyle=":"
            )
        else:
            _plot_ring(axes, ring, color=(0.5, 0.5, 0.5), linewidth=0.5)


def _draw_outdoor_plan(
    axes: Any, adapter: Any, items: list[Any], *, labels: bool = True
) -> None:
    """Site outlines: buildings + ids, pavement / terrain boundaries, fences, curbs, trees, manholes."""
    for item in items:
        ring = np.asarray(item.ring, dtype=float).reshape(-1, 2)
        kind = str(item.kind)
        if kind == "building":
            _plot_ring(axes, ring, color=MODEL_BLACK, linewidth=1.4)
            if labels:
                point = _representative(item)
                if point is not None:
                    axes.text(
                        point[0],
                        point[1],
                        str(item.label or item.id),
                        fontsize=6.0,
                        fontweight="bold",
                        color=MODEL_BLACK,
                        ha="center",
                        va="center",
                    )
        elif kind == "pavement":
            _plot_ring(axes, ring, color=PAVEMENT_GREEN, linewidth=0.7)
        elif kind in ("fence", "site_wall"):
            _plot_ring(axes, ring, color=MAGENTA, linewidth=1.0)
            if item.axis is not None and len(item.axis) >= 2:
                axis = np.asarray(item.axis, dtype=float)
                axes.plot(
                    axis[:, 0], axis[:, 1], color=MAGENTA, linewidth=0.6, linestyle=":"
                )
        elif kind == "curb":
            if item.axis is not None and len(item.axis) >= 2:
                axis = np.asarray(item.axis, dtype=float)
                axes.plot(
                    axis[:, 0], axis[:, 1], color=(0.25, 0.35, 0.75), linewidth=0.9
                )
        elif kind == "tree":
            _plot_ring(axes, ring, color=(0.15, 0.55, 0.20), linewidth=0.8)
        elif kind == "manhole":
            _plot_ring(axes, ring, color=(0.3, 0.3, 0.3), linewidth=0.7)
    # terrain boundary (the terrain element is not an Item of the dossier adapter)
    try:
        from samcloud.assistant.domains.outdoor_edits import mesh_footprint, kind_of

        for element in adapter.model.elements.values():
            if kind_of(element) != "terrain":
                continue
            footprint = mesh_footprint(element)
            if footprint is not None and not footprint.is_empty:
                exterior = np.asarray(footprint.exterior.coords, dtype=float)
                axes.plot(
                    exterior[:, 0],
                    exterior[:, 1],
                    color=(0.45, 0.55, 0.35),
                    linewidth=0.6,
                    linestyle="--",
                )
    except Exception:  # noqa: BLE001 - the terrain outline is cosmetic
        pass


# ---------------------------------------------------------------------------------------------------------- indoor
def horizontal_cut_points(adapter: Any, z_m: float) -> tuple[np.ndarray, np.ndarray]:
    """(domain xyz, class codes) of the points in the +-:data:`SLAB_HALF_M` slab at ``z_m`` (floor relative)."""
    x0, x1, y0, y1 = _cloud_bounds(adapter)
    return adapter.points(
        x0, x1, y0, y1, float(z_m) - SLAB_HALF_M, float(z_m) + SLAB_HALF_M
    )


def _render_indoor(adapter: Any, output: Path) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    storey = adapter.storey() or (0.0, 2.6)
    bounds = _cloud_bounds(adapter)
    width, height = bounds[1] - bounds[0], bounds[3] - bounds[2]

    # 1) storey top view
    xyz, codes = _subsample(
        *adapter.points(*bounds, storey[0], storey[1]), MAX_SCATTER_POINTS
    )
    figure, axes = _figure(width, height)
    if len(xyz):
        axes.scatter(
            xyz[:, 0],
            xyz[:, 1],
            s=0.4,
            c=_point_colours(adapter, codes),
            marker=".",
            linewidths=0,
            rasterized=True,
        )
    _draw_plan(axes, adapter.items(), labels=True)
    axes.set_xlim(bounds[0], bounds[1])
    axes.set_ylim(bounds[2], bounds[3])
    axes.set_aspect("equal")
    axes.tick_params(labelsize=6)
    axes.set_title(
        "storey top: classified points + model (walls, openings, furniture, rooms)",
        fontsize=8,
    )
    name = "storey_top.png"
    _save_figure(figure, output / name)
    images.append(
        {
            "name": name,
            "kind": "storey",
            "element_id": None,
            "title": "storey top view",
            "shows": "classified points (class colours) and the model linework: walls, openings, furniture / kitchen "
            "boxes, room names + areas and element ids",
        }
    )

    # 2) horizontal cuts
    for z_m in (0.9, 1.5):
        cut_xyz, cut_codes = _subsample(
            *horizontal_cut_points(adapter, z_m), MAX_SCATTER_POINTS
        )
        figure, axes = _figure(width, height)
        if len(cut_xyz):
            axes.scatter(
                cut_xyz[:, 0],
                cut_xyz[:, 1],
                s=0.8,
                c=_point_colours(adapter, cut_codes),
                marker=".",
                linewidths=0,
                rasterized=True,
            )
        _draw_plan(axes, adapter.items(), labels=False)
        axes.set_xlim(bounds[0], bounds[1])
        axes.set_ylim(bounds[2], bounds[3])
        axes.set_aspect("equal")
        axes.tick_params(labelsize=6)
        axes.set_title(
            f"horizontal cut {z_m:.2f} m (+-{SLAB_HALF_M:.2f} m): only slab points + model footprint",
            fontsize=8,
        )
        name = f"cut_{int(round(z_m * 100)):03d}.png"
        _save_figure(figure, output / name)
        images.append(
            {
                "name": name,
                "kind": "cut",
                "element_id": None,
                "title": f"horizontal cut {z_m:.2f} m",
                "shows": f"points within +-{SLAB_HALF_M:.2f} m of {z_m:.2f} m above the floor (class colours) + the "
                "model footprint (walls, openings, furniture, rooms)",
            }
        )

    # 3) room cuts through the long axis
    for item in adapter.items():
        if str(item.kind) != "room":
            continue
        image = _render_room_cut(adapter, item, storey, output)
        if image is not None:
            images.append(image)

    # 4) axonometric
    image = _render_axo(adapter, bounds, storey, output)
    if image is not None:
        images.append(image)
    return images


def _render_room_cut(
    adapter: Any, item: Any, storey: tuple[float, float], output: Path
) -> dict[str, Any] | None:
    main = item.main_axis
    if main is None:
        return None
    p0, direction, length = main
    p0 = np.asarray(p0, dtype=float)
    direction = np.asarray(direction, dtype=float)
    normal = np.asarray((-direction[1], direction[0]))
    ring = np.asarray(item.ring, dtype=float).reshape(-1, 2)
    if not len(ring):
        return None
    along = ring @ direction
    s_min, s_max = float(along.min()) - 0.3, float(along.max()) + 0.3
    x0, x1, y0, y1 = _cloud_bounds(adapter)
    xyz, codes = adapter.points(x0, x1, y0, y1, storey[0], storey[1])
    if len(xyz):
        rel = xyz[:, :2] - p0
        s = rel @ direction
        across = rel @ normal
        keep = (np.abs(across) <= ROOM_SECTION_HALF_M) & (s >= s_min) & (s <= s_max)
        projected = np.column_stack([s[keep], xyz[keep, 2]])
        codes = codes[keep]
        projected, codes = _subsample(projected, codes, MAX_SCATTER_POINTS)
    else:
        projected = np.zeros((0, 2))
    figure, axes = _figure(s_max - s_min, max(storey[1] - storey[0], 0.5))
    if len(projected):
        axes.scatter(
            projected[:, 0],
            projected[:, 1],
            s=1.4,
            c=_point_colours(adapter, codes),
            marker=".",
            linewidths=0,
            rasterized=True,
        )
    # model elements cut by the vertical plane
    try:
        from shapely.geometry import LineString

        line = LineString([p0 + direction * s_min, p0 + direction * s_max])
        for other in adapter.items():
            if str(other.kind) in ("room", "pavement", "building", "terrain"):
                continue
            intersection = other.polygon().intersection(line)
            points = _geom_coords(intersection)
            if not len(points):
                continue
            s_values = np.unique(np.round((points - p0) @ direction, 2))
            z0, z1 = other.z if other.z is not None else storey
            color = (
                MAGENTA
                if str(other.kind) == "wall"
                else LINE_ORANGE
                if str(other.kind) == "furniture"
                else DXF_BLUE
            )
            for value in s_values:
                axes.plot([value, value], [z0, z1], color=color, linewidth=1.1)
    except Exception as error:  # noqa: BLE001 - the points are the main content
        LOGGER.info("overview: room cut model lines failed (%s)", type(error).__name__)
    axes.axhline(storey[1], color=(0.3, 0.3, 0.3), linewidth=0.7, linestyle="--")
    axes.axhline(storey[0], color=(0.3, 0.3, 0.3), linewidth=0.7, linestyle="--")
    axes.set_xlim(s_min, s_max)
    axes.set_ylim(
        min(storey[0] - 0.2, storey[0]), max(storey[1] + 0.2, storey[1] + 0.2)
    )
    axes.tick_params(labelsize=6)
    axes.set_xlabel("along the room's long axis (m)", fontsize=6)
    axes.set_ylabel("height (m)", fontsize=6)
    axes.set_title(
        f"room cut {item.label or item.id} ({item.id}) through the long axis",
        fontsize=8,
    )
    name = f"room_{_safe_name(item.id)}.png"
    _save_figure(figure, output / name)
    return {
        "name": name,
        "kind": "room",
        "element_id": str(item.id),
        "title": f"room cut {item.label or item.id}",
        "shows": f"vertical cut through the long axis of room {item.label or item.id} ({item.id}), points within "
        f"+-{ROOM_SECTION_HALF_M:.2f} m, the walls / furniture the plane cuts and the ceiling height",
    }


def _render_axo(
    adapter: Any,
    bounds: tuple[float, float, float, float],
    storey: tuple[float, float],
    output: Path,
) -> dict[str, Any] | None:
    try:
        from samcloud.tools.class_audit.cameras import View
        from samcloud.tools.class_audit.render import (
            draw_box,
            label,
            render_view,
            save_rgb,
            spot_cameras,
        )
    except Exception as error:  # noqa: BLE001 - the axonometric view is one of several pictures
        LOGGER.info(
            "overview: axonometric renderer unavailable (%s)", type(error).__name__
        )
        return None
    xyz, codes = adapter.points(*bounds, storey[0], storey[1])
    xyz, codes = _subsample(xyz, codes, MAX_AXO_POINTS)
    if not len(xyz):
        return None
    colours = (_point_colours(adapter, codes) * 255.0).clip(0, 255).astype(np.uint8)
    box_min = [float(xyz[:, 0].min()), float(xyz[:, 1].min()), float(xyz[:, 2].min())]
    box_max = [float(xyz[:, 0].max()), float(xyz[:, 1].max()), float(xyz[:, 2].max())]
    cameras = spot_cameras(box_min, box_max, 0.3, width=1200, height=900)
    view = View.from_dict(cameras[0])
    image = render_view(xyz, colours, view, splat=2, shade=True)
    for item in adapter.items():
        if str(item.kind) in ("room", "pavement"):
            continue
        ring = np.asarray(item.ring, dtype=float).reshape(-1, 2)
        if not len(ring):
            continue
        z0, z1 = item.z if item.z is not None else storey
        lo = [float(ring[:, 0].min()), float(ring[:, 1].min()), float(min(z0, z1))]
        hi = [float(ring[:, 0].max()), float(ring[:, 1].max()), float(max(z0, z1))]
        draw_box(image, view, lo, hi, colour=(200, 0, 200), thickness=1)
    label(
        image, f"axonometric | {len(xyz):,} pts | class colours | magenta = model boxes"
    )
    path = output / "axo.png"
    try:
        save_rgb(path, image)
    except Exception as error:  # noqa: BLE001 - missing OpenCV only loses this picture
        LOGGER.info(
            "overview: axonometric image not written (%s)", type(error).__name__
        )
        return None
    return {
        "name": path.name,
        "kind": "axo",
        "element_id": None,
        "title": "axonometric view",
        "shows": "axonometric view of the classified cloud (class colours) with the model boxes in magenta",
    }


# --------------------------------------------------------------------------------------------------------- outdoor
def _render_outdoor(adapter: Any, output: Path) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    bounds = _cloud_bounds(adapter)
    width, height = bounds[1] - bounds[0], bounds[3] - bounds[2]

    # 1) site overview top view
    xyz, codes = _subsample(*adapter.points(*bounds, None, None), MAX_SCATTER_POINTS)
    figure, axes = _figure(width, height)
    if len(xyz):
        axes.scatter(
            xyz[:, 0],
            xyz[:, 1],
            s=0.3,
            c=_point_colours(adapter, codes),
            marker=".",
            linewidths=0,
            rasterized=True,
        )
    _draw_outdoor_plan(axes, adapter, adapter.items(), labels=True)
    axes.set_xlim(bounds[0], bounds[1])
    axes.set_ylim(bounds[2], bounds[3])
    axes.set_aspect("equal")
    axes.tick_params(labelsize=6)
    axes.set_title(
        "site overview: buildings (ids), pavement / terrain, fences, trees, curbs, manholes",
        fontsize=8,
    )
    name = "site_top.png"
    _save_figure(figure, output / name)
    images.append(
        {
            "name": name,
            "kind": "site",
            "element_id": None,
            "title": "site overview",
            "shows": "site top view: classified points (class colours), buildings with footprint + id, roads / "
            "pavement / terrain boundaries, fences, trees, curbs and manholes; vehicles are point clusters "
            f"of the classes {VEHICLE_CODES} where present",
        }
    )

    # 2) per building roof + facades
    for item in adapter.items():
        if str(item.kind) != "building":
            continue
        roof = _render_building_roof(adapter, item, output)
        if roof is not None:
            images.append(roof)
        images.extend(_render_building_facades(adapter, item, output))
    return images


def _building_geometry(item: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    params = item.element.params
    vertices = np.asarray(params.vertices, dtype=float)
    triangles = np.asarray(params.triangles, dtype=np.int64)
    roles = np.asarray(
        getattr(params, "face_roles", []) or [1] * len(triangles), dtype=np.int64
    )
    return vertices, triangles, roles


def _render_building_roof(
    adapter: Any, item: Any, output: Path
) -> dict[str, Any] | None:
    from samcloud.assistant.domains.outdoor_edits import (
        building_heights,
        kind_of,
        mesh_footprint,
    )

    try:
        vertices, triangles, roles = _building_geometry(item)
        heights = building_heights(item.element)
        footprint = mesh_footprint(item.element)
    except Exception as error:  # noqa: BLE001 - a broken building mesh still gets no roof picture
        LOGGER.info(
            "overview: roof of %s unavailable (%s)", item.id, type(error).__name__
        )
        return None
    if footprint is None or footprint.is_empty:
        return None
    x0, y0, x1, y1 = footprint.bounds
    margin = 0.5
    eave, ridge = float(heights["eave"]), float(heights["ridge"])
    xyz, codes = adapter.points(
        x0 - margin, x1 + margin, y0 - margin, y1 + margin, eave - 0.1, ridge + 0.5
    )
    figure, axes = _figure((x1 - x0) + 2 * margin, (y1 - y0) + 2 * margin)
    if len(xyz):
        axes.scatter(
            xyz[:, 0],
            xyz[:, 1],
            s=1.2,
            c=xyz[:, 2],
            cmap="viridis",
            marker=".",
            linewidths=0,
            rasterized=True,
        )
        try:
            from matplotlib.colors import Normalize

            scalar = axes.collections[-1]
            scalar.set_norm(
                Normalize(
                    vmin=float(np.percentile(xyz[:, 2], 2)),
                    vmax=float(np.percentile(xyz[:, 2], 98)),
                )
            )
        except Exception:  # noqa: BLE001 - the DSM colours still show the shape
            pass
    try:
        ring = np.asarray(footprint.exterior.coords, dtype=float)
        axes.plot(ring[:, 0], ring[:, 1], color=MODEL_BLACK, linewidth=1.0)
    except Exception:  # noqa: BLE001 - outline is cosmetic
        pass
    # roof edges / ridges / valleys
    try:
        from samcloud.outdoor_model.buildings import roof_lines

        if len(triangles) and np.any(roles == 2):
            for chain in roof_lines(vertices, triangles[roles == 2]):
                chain = np.asarray(chain, dtype=float)
                if len(chain) >= 2:
                    axes.plot(chain[:, 0], chain[:, 1], color=ROOF_LINE, linewidth=1.1)
    except Exception as error:  # noqa: BLE001 - roof edges are informative
        LOGGER.info(
            "overview: roof lines of %s unavailable (%s)", item.id, type(error).__name__
        )
    # beams of this building
    try:
        from matplotlib.patches import Polygon as MplPolygon
        from samcloud.outdoor_model.buildings import _rectangle

        for element in adapter.model.elements.values():
            if (
                kind_of(element) != "beam"
                or getattr(element, "building_id", None) != item.id
            ):
                continue
            p = element.params
            start, end = np.asarray(p.start, float), np.asarray(p.end, float)
            corners = _rectangle(
                (start + end) / 2.0,
                end - start,
                float(np.linalg.norm(end - start)),
                float(p.width),
            )
            axes.add_patch(
                MplPolygon(
                    corners, closed=True, fill=False, edgecolor=DXF_BLUE, linewidth=1.0
                )
            )
    except Exception:  # noqa: BLE001 - beams are optional
        pass
    axes.set_xlim(x0 - margin, x1 + margin)
    axes.set_ylim(y0 - margin, y1 + margin)
    axes.set_aspect("equal")
    axes.tick_params(labelsize=6)
    axes.set_title(
        f"roof top {item.label or item.id}: DSM-coloured points + roof edges, ridges and beams",
        fontsize=8,
    )
    name = f"building_{_safe_name(item.id)}_roof.png"
    _save_figure(figure, output / name)
    return {
        "name": name,
        "kind": "roof",
        "element_id": str(item.id),
        "title": f"roof top {item.label or item.id}",
        "shows": f"roof top view of building {item.id}: points above the eaves coloured by height (DSM), roof edges / "
        "ridges / valleys and beams",
    }


def _facade_planes(item: Any) -> list[dict[str, Any]]:
    """Main facade planes of a building from its footprint edges: ``[{normal, tangent, offset, s0, s1}]`` (max 4)."""
    from samcloud.assistant.domains.outdoor_edits import mesh_footprint

    try:
        footprint = mesh_footprint(item.element)
    except Exception:  # noqa: BLE001 - no footprint, no facades
        return []
    if footprint is None or footprint.is_empty:
        return []
    ring = np.asarray(footprint.exterior.coords, dtype=float)[:-1]
    if len(ring) < 3:
        return []
    edges = np.roll(ring, -1, axis=0) - ring
    lengths = np.linalg.norm(edges, axis=1)
    keep = lengths >= 0.5
    if not keep.any():
        return []
    edges, lengths = edges[keep], lengths[keep]
    angles = np.degrees(np.arctan2(edges[:, 1], edges[:, 0])) % 180.0
    midpoints = ring[keep] + edges / 2.0
    order = np.argsort(angles)
    groups: list[list[int]] = []
    for index in order:
        if (
            groups
            and abs(
                float(angles[index]) - float(np.mean([angles[i] for i in groups[-1]]))
            )
            <= 12.0
        ):
            groups[-1].append(int(index))
        else:
            groups.append([int(index)])
    # wrap-around: merge the first and last group when they are the same direction across 0 / 180
    if len(groups) > 1:
        first, last = groups[0], groups[-1]
        wrapped = abs(
            float(np.mean([angles[i] for i in first]))
            + 180.0
            - float(np.mean([angles[i] for i in last]))
        )
        if wrapped <= 12.0:
            groups[0] = last + first
            groups.pop()
    candidates: list[dict[str, Any]] = []
    for group in groups:
        if not group:
            continue
        # average direction mod pi through the doubled angle
        doubled = np.radians(2.0 * angles[group])
        angle = (
            float(
                np.degrees(np.arctan2(np.sin(doubled).mean(), np.cos(doubled).mean()))
                / 2.0
            )
            % 180.0
        )
        tangent = np.asarray(
            (math.cos(math.radians(angle)), math.sin(math.radians(angle)))
        )
        normal = np.asarray((-tangent[1], tangent[0]))
        offsets = midpoints[group] @ normal
        order_offsets = np.argsort(offsets)
        start = 0
        for position in range(1, len(order_offsets) + 1):
            if (
                position == len(order_offsets)
                or offsets[order_offsets[position]] - offsets[order_offsets[start]]
                > 0.6
            ):
                members = [group[i] for i in order_offsets[start:position]]
                positions = order_offsets[start:position]
                if members:
                    d = float(np.median(offsets[positions]))
                    s_values = ring @ tangent
                    candidates.append(
                        {
                            "normal": normal,
                            "tangent": tangent,
                            "offset": d,
                            "s0": float(s_values.min()),
                            "s1": float(s_values.max()),
                            "length": float(lengths[members].sum()),
                        }
                    )
                start = position
    candidates.sort(key=lambda row: -row["length"])
    chosen: list[dict[str, Any]] = []
    for candidate in candidates:
        if any(
            abs(candidate["offset"] - other["offset"]) < 0.4
            and abs(float(candidate["normal"] @ other["normal"])) > 0.95
            for other in chosen
        ):
            continue
        chosen.append(candidate)
        if len(chosen) >= 4:
            break
    return chosen


def _opening_records(adapter: Any) -> list[dict[str, Any]]:
    """Modelled windows / doors as facade rectangles in local metres: ``{kind, p0, p1, sill_z, head_z}``."""
    from samcloud.assistant.domains.outdoor_edits import kind_of

    elements = list(adapter.model.elements.values())
    by_id = {getattr(element, "id", None): element for element in elements}
    records: list[dict[str, Any]] = []
    for opening in elements:
        if kind_of(opening) != "opening":
            continue
        host = by_id.get(getattr(opening.params, "host_wall_id", None))
        if host is None or kind_of(host) != "wall":
            continue
        filling = next(
            (
                element
                for element in elements
                if kind_of(element) in ("window", "door")
                and getattr(getattr(element, "params", None), "opening_id", None)
                == opening.id
            ),
            None,
        )
        try:
            a = np.asarray(host.params.start, dtype=float)
            b = np.asarray(host.params.end, dtype=float)
            length = float(np.linalg.norm(b - a))
            if length <= 1e-9:
                continue
            direction = (b - a) / length
            centre = float(opening.params.position_along_axis)
            width = float(opening.params.width)
            sill = float(host.params.base_offset) + float(opening.params.sill_height)
            head = sill + float(opening.params.height)
            p0 = a + direction * (centre - width / 2.0)
            p1 = a + direction * (centre + width / 2.0)
            records.append(
                {
                    "kind": kind_of(filling) if filling is not None else "opening",
                    "id": opening.id,
                    "direction": direction,
                    "p0": p0[:2],
                    "p1": p1[:2],
                    "sill_z": sill,
                    "head_z": head,
                }
            )
        except (AttributeError, TypeError, ValueError):
            continue
    return records


def _render_building_facades(
    adapter: Any, item: Any, output: Path
) -> list[dict[str, Any]]:
    from samcloud.assistant.domains.outdoor_edits import building_heights
    from samcloud.assistant.domains.outdoor_edits import mesh_footprint

    planes = _facade_planes(item)
    if not planes:
        return []
    records = _opening_records(adapter)
    try:
        heights = building_heights(item.element)
        footprint = mesh_footprint(item.element)
    except Exception:  # noqa: BLE001 - no heights, no facade picture
        return []
    ground, eave = float(heights["ground"]), float(heights["eave"])
    x0, y0, x1, y1 = footprint.bounds
    z0, z1 = ground - 0.3, float(heights["ridge"]) + 0.4
    images: list[dict[str, Any]] = []
    for index, plane in enumerate(planes[:4]):
        normal, tangent = plane["normal"], plane["tangent"]
        offset, s0, s1 = plane["offset"], plane["s0"], plane["s1"]
        xyz, codes = adapter.points(x0 - 0.5, x1 + 0.5, y0 - 0.5, y1 + 0.5, z0, z1)
        if len(xyz):
            across = xyz[:, :2] @ normal - offset
            along = xyz[:, :2] @ tangent
            keep = (np.abs(across) <= FACADE_BAND_M) & (along >= s0) & (along <= s1)
            xyz, codes, along = xyz[keep], codes[keep], along[keep]
            # ``along`` is subsampled with the same index as the points (before, only xyz / codes were: a facade
            # band with more than MAX_SCATTER_POINTS points failed with "x and y must be the same size")
            xyz, codes, along = _subsample_with(xyz, codes, along, MAX_SCATTER_POINTS)
        else:
            along = np.zeros(0)
        figure, axes = _figure(max(s1 - s0, 0.5), max(z1 - z0, 0.5))
        if len(xyz):
            axes.scatter(
                along,
                xyz[:, 2],
                s=1.2,
                c=_point_colours(adapter, codes),
                marker=".",
                linewidths=0,
                rasterized=True,
            )
        axes.axhline(ground, color=(0.35, 0.35, 0.35), linewidth=0.7, linestyle="--")
        axes.axhline(eave, color=(0.35, 0.35, 0.35), linewidth=0.7, linestyle="--")
        # modelled windows / doors on this facade
        for record in records:
            direction = np.asarray(record["direction"], dtype=float)
            if abs(float(direction @ plane["tangent"])) < 0.95:
                continue
            p0 = np.asarray(record["p0"], dtype=float)
            if abs(float(p0 @ normal) - offset) > 0.6:
                continue
            s_start = float(p0 @ tangent)
            s_end = float(np.asarray(record["p1"], dtype=float) @ tangent)
            left, right = sorted((s_start, s_end))
            if right < s0 or left > s1:
                continue
            color = MAGENTA if record["kind"] == "window" else DXF_BLUE
            axes.plot(
                [left, right, right, left, left],
                [
                    record["sill_z"],
                    record["sill_z"],
                    record["head_z"],
                    record["head_z"],
                    record["sill_z"],
                ],
                color=color,
                linewidth=1.1,
            )
        axes.set_xlim(s0, s1)
        axes.set_ylim(z0, z1)
        axes.tick_params(labelsize=6)
        axes.set_xlabel("along the facade (m)", fontsize=6)
        axes.set_ylabel("height (m, local)", fontsize=6)
        azimuth = (math.degrees(math.atan2(normal[1], normal[0])) + 360.0) % 360.0
        axes.set_title(
            f"{item.label or item.id} facade {index + 1}/{len(planes)} (normal {azimuth:.0f} deg)",
            fontsize=8,
        )
        name = f"building_{_safe_name(item.id)}_facade_{index}.png"
        _save_figure(figure, output / name)
        images.append(
            {
                "name": name,
                "kind": "facade",
                "element_id": str(item.id),
                "title": f"{item.label or item.id} facade {index + 1}",
                "shows": f"orthographic elevation {index + 1}/{len(planes)} of building {item.id}: wall points "
                f"within +-{FACADE_BAND_M:.2f} m of the facade plane, modelled windows (magenta) / doors "
                "(blue) rectangles, ground and eaves line",
            }
        )
    return images


# ------------------------------------------------------------------------------------------------------------- API
def build_overview(
    project: Path | str,
    scope: str,
    kind: str,
    *,
    model: Any = None,
    cloud: Any = None,
    force: bool = False,
) -> dict[str, Any]:
    """Render (or reuse) the overview set of one scope; returns the index dict (``cached`` True when reused).

    ``model`` / ``cloud`` may be injected (tests, the review's proposal model); otherwise the plan / scene of the project
    and its classified cloud are loaded.  ``force`` re-renders although the inputs are unchanged.
    """
    project = Path(project)
    scope = str(scope)
    kind = str(kind)
    if kind not in ("indoor", "outdoor"):
        raise ValueError(f"unknown overview kind {kind!r} (indoor, outdoor)")
    if model is None:
        model = _load_model(project, scope, kind)
    adapter = _adapter(project, scope, kind, model, cloud)
    key = _input_key(project, scope, kind, adapter)
    folder = overview_dir(project, scope)
    index_path = folder / INDEX_NAME
    if not force and index_path.is_file():
        existing = _read_index(project, scope)
        if (
            isinstance(existing, dict)
            and existing.get("key") == key
            and existing.get("schema_version") == 1
            and all(
                (folder / str(image.get("name"))).is_file()
                for image in existing.get("images") or []
            )
        ):
            return {**existing, "cached": True}
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "outdoor":
        images = _render_outdoor(adapter, folder)
    else:
        images = _render_indoor(adapter, folder)
    for image in images:
        try:
            image["size_bytes"] = int((folder / str(image["name"])).stat().st_size)
        except OSError:
            image["size_bytes"] = 0
    index = {
        "schema_version": 1,
        "version": OVERVIEW_VERSION,
        "kind": kind,
        "scope": scope,
        "key": key,
        "image_count": len(images),
        "images": images,
    }
    _write_index(project, scope, index)
    return {**index, "cached": False}


def load_overview(project: Path | str, scope: str) -> dict[str, Any] | None:
    """The cached index of a scope, or None when there is none."""
    return _read_index(Path(project), str(scope))


def overview_index_text(project: Path | str, scope: str, kind: str) -> str:
    """Text-only index of the overviews of a scope (no rendering of pictures, no images attached)."""
    project, scope = Path(project), str(scope)
    index = load_overview(project, scope)
    if index is None:
        try:
            index = build_overview(project, scope, kind)
        except Exception as error:  # noqa: BLE001 - the text index is informative only
            LOGGER.info("overview: index unavailable (%s)", type(error).__name__)
            return json.dumps(
                {
                    "kind": kind,
                    "scope": scope,
                    "images": [],
                    "note": "no overview pictures available",
                },
                ensure_ascii=False,
            )
    return json.dumps(
        {
            "kind": index.get("kind"),
            "scope": index.get("scope"),
            "images": index.get("images") or [],
            "note": "text-only index (small context window: no images attached)",
        },
        ensure_ascii=False,
        sort_keys=True,
    )


__all__ = [
    "FACADE_BAND_M",
    "INDEX_NAME",
    "MAX_SIDE_PX",
    "OVERVIEW_VERSION",
    "ROOM_SECTION_HALF_M",
    "SLAB_HALF_M",
    "VEHICLE_CODES",
    "build_overview",
    "horizontal_cut_points",
    "load_overview",
    "overview_dir",
    "overview_index_text",
]
