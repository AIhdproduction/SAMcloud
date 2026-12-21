# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Road markings from the ground orthophoto (``markings.ortho``), typed and vectorised with the TerraMark rules.

The point classification gives road markings (class 82) only when the segmentation labelled them; in many captures that
class is empty.  The colour ortho of the outdoor run (:class:`samcloud.environment.ortho_rgb.OrthoRGB`, the top-down
raster of the coloured cloud, ``cache/ortho_rgb.pkl``) shows them clearly, so they are detected there:

* only on the pavement (``kinds``, default the road polygons of the pavement step), ``edge_margin_m`` inside its edge
  (no curb stone or kerb shadow);
* white paint: lightness ``white_contrast`` above the local pavement median and low chroma; yellow paint: b* (yellow)
  ``yellow_contrast`` above the local median and a yellow hue;
* paint is flat: a cell more than ``max_height_m`` above the ground (the final TIN, which runs under parked cars) is no
  paint; paint within ``object_margin_m`` of a movable object footprint (vehicle, machine, material: the
  ``movable_footprints`` of the pavement step) is cut away, and a part lying mostly on such a footprint is dropped
  (no markings on vehicles or other objects);
* the mask is cleaned like TerraMark does it (holes up to ``fill_hole_m2`` filled, pieces up to ``merge_gap_m`` apart
  form one marking -- arrow head and shaft) and split into parts; every part gets a TerraMark class and a type:

  ========== ========== ==========================================================================================
  type       class      rule / geometry
  ========== ========== ==========================================================================================
  line       Straight   band up to ``band_max_width_m`` wide (centre line; up to ``line_max_width_m`` a line with
                        width, wider a 4-point rectangle with perpendicular end caps); curved thin bands: centre line
  dash       Straight   thin band up to ``dash_max_length_m`` with a collinear neighbour ``dash_gap_m`` away
  zebra      Straight   >= ``zebra_min_stripes`` parallel stripes ``zebra_width_m`` wide, ``zebra_pitch_m`` apart
  parking    Straight   >= ``parking_min_lines`` parallel thin lines ``parking_pitch_m`` apart (stall separators)
  transverse Straight   a single band perpendicular to the road (stop / give-way bar)
  triangle   Triangle   best triangle within ``triangle_min_iou`` (exactly 3 points; rows share their base line)
  arrow      Arrow      head ``arrow_head_ratio`` times wider than the shaft (outline, at most ``arrow_max_points``)
  rest       Rest       other symbols / text (outline, at most ``outline_max_points``)
  ========== ========== ==========================================================================================

* straight lines and rectangles within ``parallel_snap_deg`` of the local road direction (the nearest long road edge)
  are turned exactly parallel to it, those near the perpendicular exactly perpendicular (stop bars, zebra stripes);
  outlines keep vertices at least ``min_vertex_spacing_m`` apart and no needle below ``min_angle_deg`` (no raster
  stairs: every marking is a clean, editable vector with its type).

The result are :class:`samcloud.outdoor_model.civil.MarkingFeature` objects (local frame, ``evidence.notes["type"]``);
the existing builder (:func:`samcloud.outdoor_model.civil.build_civil_elements`) puts them 7 mm above the final TIN and
writes DXF ``S-MARK`` (attribute ``Typ``) and the IFC annotation (pset ``Typ``), exactly like the point markings.
:func:`marking_checks` verifies "0 below the road" and "only on pavement" on the built elements.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

# marking type -> (TerraMark class, label of the IFC / DXF attribute "Typ")
MARKING_TYPES: dict[str, tuple[str, str]] = {
    "line": ("Straight", "Linie"),
    "dash": ("Straight", "Leitlinie"),
    "zebra": ("Straight", "Fussgängerstreifen"),
    "parking": ("Straight", "Parkfeld"),
    "transverse": ("Straight", "Querlinie"),
    "triangle": ("Triangle", "Dreieck"),
    "arrow": ("Arrow", "Pfeil"),
    "rest": ("Rest", "Sonstige"),
}

DEFAULT_MARKINGS: dict[str, Any] = {
    "enabled": True,
    "kinds": ["road"],           # pavement kinds the markings are searched on
    "edge_margin_m": 0.15,       # ... this far inside the pavement edge
    "background_m": 2.0,         # local pavement median of lightness / yellowness (square window)
    "white_contrast": 15.0,      # white paint: L* this much above the pavement median ...
    "white_max_chroma": 22.0,    # ... and nearly grey
    "yellow_contrast": 14.0,     # yellow paint: b* this much above the pavement median ...
    "yellow_min_b": 18.0,        # ... at least this yellow ...
    "yellow_hue_deg": [55.0, 105.0],  # ... with a yellow hue (Lab hue angle)
    "max_height_m": 0.08,        # paint lies flat: at most this far from the ground / local pavement height (objects on the road are not)
    "close_m": 0.03,             # gaps in the paint up to this wide are closed
    "surround_m": 0.2,           # paint stands out from its whole surrounding (this wide ring) ...
    "surround_contrast": 8.0,    # ... by this much (L*, yellow b*) over its upper quartile (no lit strip along a shadow edge)
    "fill_hole_m2": 0.15,        # TerraMark vector_min_notch_area_m2: smaller holes in the paint are filled
    "merge_gap_m": 0.25,         # TerraMark arrow_merge_max_gap_m: paint pieces this close are one marking (arrow head + shaft)
    "object_margin_m": 0.0,      # paint within this of an object footprint (vehicle, machine, material, manhole, control point target) is no marking ...
    "object_max_share": 0.5,     # ... and a part lying this much on that zone is dropped completely (white car roof)
    "control_point_radius_m": 0.6,  # a control point target (white target on the road) is an object of this radius
    "min_area_m2": 0.05,         # smaller parts are noise
    "min_length_m": 0.5,         # shorter parts are noise (= the shortest line piece the processing boundary clip keeps)
    "paint_ring_m": 0.45,        # paint colour gate (triangle, arrow, branched lines, rest): pavement ring this wide ...
    "texture_max_iqr": 15.0,     # ... calm (lightness IQR; branch / leaf shadow patterns are not) ...
    "paint_white_contrast": 25.0,  # ... and white paint L* this much above it ...
    "paint_white_over_sun": 10.0,  # ... and this much above the sunlit pavement nearby (a sun gap in a shadow is not) ...
    "sun_window_m": 20.0,        # ... (upper quartile of the pavement lightness in this window) ...
    "paint_gate_below_m": 2.0,   # ... bands and lines shorter than this pass the gate too
    "paint_yellow_contrast": 15.0,  # ... or yellow paint b* this much above it
    "rest_min_length_m": 1.0,    # an irregular part (no line, triangle or arrow) shorter than this is no marking (drain cover, stain)
    "line_min_width_m": 0.05,    # plausible line widths (stroke width of the part)
    "line_max_width_m": 0.35,    # up to this a band is a centre line with width, wider a rectangle
    "line_min_ratio": 4.0,       # a curved line is this many times longer than wide
    "band_max_width_m": 0.60,    # TerraMark gerade_max_width_m: a straight band (line, dash, stripe, bar) is at most this wide ...
    "band_min_aspect": 1.5,      # ... TerraMark gerade_min_aspect: this many times longer than wide ...
    "band_min_fill": 0.75,       # ... and fills its rectangle at least this much
    "triangle_min_iou": 0.75,    # a part this close to its best triangle is a triangle (exactly 3 points)
    "triangle_max_area_m2": 3.0,
    "triangle_align_gap_m": 3.0,     # TerraMark triangle_align_max_gap_m: triangles this close form a row ...
    "triangle_align_shift_m": 0.10,  # ... whose base edges move at most this far onto the shared base line
    "arrow_length_m": [1.5, 9.0],    # plausible arrow length ...
    "arrow_area_m2": [0.2, 8.0],     # ... and area
    "arrow_head_ratio": 2.0,     # arrow: its widest end is this many times wider than the shaft
    "arrow_max_points": 64,      # TerraMark arrow_edge_fit_max_vertices
    "outline_max_points": 72,    # TerraMark vector_guaranteed_outline_max_points (other markings) ...
    "outline_min_iou": 0.90,     # ... simplified as far as the outline stays this close to the paint
    "min_vertex_spacing_m": 0.10,  # TerraMark vector_min_point_spacing_m
    "min_angle_deg": 15.0,       # TerraMark vector_min_interior_angle_deg (no needles)
    "group_angle_deg": 10.0,     # bands of a group (dashes, zebra, parking row) are this parallel
    "dash_max_length_m": 6.5,    # a dash is at most this long ...
    "dash_gap_m": [1.0, 15.0],   # ... with a collinear neighbour this far away (and at least half a dash)
    "dash_offset_m": 0.3,        # ... at most this far beside its axis
    "zebra_width_m": [0.3, 0.7], # zebra stripe width ...
    "zebra_pitch_m": [0.7, 1.6], # ... centre distance of neighbouring stripes ...
    "zebra_min_stripes": 3,      # ... and at least this many stripes
    "parking_max_width_m": 0.25, # parking stall separators: thin lines ...
    "parking_length_m": [1.5, 7.0],  # ... this long ...
    "parking_pitch_m": [2.0, 7.0],   # ... one stall width (or one parallel-parking stall length) apart ...
    "parking_min_lines": 3,      # ... at least this many in a row
    "max_width_m": 6.0,          # a polygon wider than this in both directions is no marking (light pavement patch)
    "max_fill_area_m2": 40.0,    # ... nor one larger than this
    "simplify_m": 0.03,          # centre line simplification
    "rect_iou": 0.8,             # a polygon this close to its rectangle becomes the rectangle
    "parallel_snap_deg": 8.0,    # lines / rectangles this close to parallel / perpendicular to the road are snapped
    "road_edge_search_m": 6.0,   # the road direction comes from the longest road edge within this distance
    "dedupe_m": 0.15,            # an ortho marking this close to a point marking (class 82) is the same marking
}


def marking_settings(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """``markings.ortho`` completed with defaults."""
    result = {key: (list(item) if isinstance(item, list) else item) for key, item in DEFAULT_MARKINGS.items()}
    for key, item in (value or {}).items():
        if key not in result:
            continue
        default = DEFAULT_MARKINGS[key]
        if isinstance(default, bool):
            result[key] = bool(item)
        elif isinstance(default, float):
            result[key] = float(item)
        elif isinstance(default, int):
            result[key] = int(item)
        elif isinstance(default, list):
            result[key] = list(item) if isinstance(item, (list, tuple)) else [item]
        else:
            result[key] = item
    return result


def marking_type_label(kind: str | None) -> str | None:
    """German label of a marking type (IFC / DXF attribute ``Typ``); None for an unknown / missing type."""
    entry = MARKING_TYPES.get(str(kind)) if kind else None
    return entry[1] if entry else None


# ------------------------------------------------------------------------------------------------------- raster
def _local_median(values: np.ndarray, mask: np.ndarray, cell: float, window_m: float) -> np.ndarray:
    """Median of ``values`` over ``mask`` in a ``window_m`` square around every cell (coarse raster, nearest fill)."""
    import cv2
    import scipy.ndimage as ndi

    step = max(1, int(round(0.09 / cell)))
    small, seen = values[::step, ::step], mask[::step, ::step]
    if not seen.any():
        return np.full(values.shape, float(np.median(values)), dtype=np.float32)
    if not seen.all():
        small = small[tuple(ndi.distance_transform_edt(~seen, return_distances=False, return_indices=True))]
    size = max(3, int(round(window_m / (cell * step))) | 1)
    filtered = ndi.median_filter(small, size=size, mode="nearest")
    return cv2.resize(filtered.astype(np.float32), (values.shape[1], values.shape[0]), interpolation=cv2.INTER_LINEAR)


def _lit_level(lightness: np.ndarray, mask: np.ndarray, cell: float, window_m: float, step_m: float = 0.5) -> np.ndarray:
    """Upper-quartile pavement lightness in a ``window_m`` square around every cell (``step_m`` raster, nearest fill):
    the level of the sunlit pavement, also inside a shadow that is smaller than the window."""
    import cv2
    import scipy.ndimage as ndi

    step = max(1, int(round(step_m / cell)))
    small, seen = lightness[::step, ::step], mask[::step, ::step]
    if not seen.any():
        return np.full(lightness.shape, float(np.percentile(lightness, 75)), dtype=np.float32)
    small = np.where(seen, small, np.nan)
    size = max(3, int(round(window_m / (cell * step))) | 1)
    level = ndi.generic_filter(small, lambda v: np.nanpercentile(v, 75) if np.isfinite(v).any() else np.nan, size=size, mode="nearest")
    known = np.isfinite(level)
    if not known.all():
        level = level[tuple(ndi.distance_transform_edt(~known, return_distances=False, return_indices=True))]
    return cv2.resize(level.astype(np.float32), (lightness.shape[1], lightness.shape[0]), interpolation=cv2.INTER_LINEAR)


def _pavement_mask(polygons: list, xmin: float, ymax: float, cell: float, shape: tuple[int, int], margin_m: float) -> np.ndarray:
    from rasterio import features
    from rasterio.transform import Affine
    from shapely.ops import unary_union

    if not polygons:
        return np.zeros(shape, dtype=bool)
    area = unary_union(polygons)
    if margin_m:
        area = area.buffer(-margin_m)
    if area.is_empty:
        return np.zeros(shape, dtype=bool)
    transform = Affine(cell, 0.0, xmin, 0.0, -cell, ymax)
    return features.rasterize([(area, 1)], out_shape=shape, transform=transform, fill=0, dtype=np.uint8).astype(bool)


def _ground_raster(height: Callable[[np.ndarray], np.ndarray], xmin: float, ymax: float, cell: float, shape: tuple[int, int],
                   step_m: float = 0.3) -> np.ndarray:
    """Ground height per cell from ``height(xy)`` sampled on a ``step_m`` grid (bilinear up-sampling; NaN where unknown)."""
    import cv2

    step = max(1, int(round(step_m / cell)))
    rows, cols = np.arange(0, shape[0], step), np.arange(0, shape[1], step)
    cc, rr = np.meshgrid(cols, rows)
    xy = np.column_stack((xmin + (cc.ravel() + 0.5) * cell, ymax - (rr.ravel() + 0.5) * cell))
    coarse = np.asarray(height(xy), dtype=np.float32).reshape(rr.shape)
    if coarse.shape[0] < 2 or coarse.shape[1] < 2:
        return np.full(shape, float(np.nanmedian(coarse)) if np.isfinite(coarse).any() else np.nan, dtype=np.float32)
    return cv2.resize(coarse, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def paint_mask(rgb: np.ndarray, valid: np.ndarray, pavement: np.ndarray, cell: float, settings: Mapping[str, Any] | None = None, *,
               height: np.ndarray | None = None, ground: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(paint mask, colour code 1 white / 2 yellow / 3 blue / 4 red) of a top-down colour raster limited to ``pavement & valid``; with
    ``height`` (the surface height per cell) only cells within ``max_height_m`` of the ground count: paint is flat,
    white objects standing on the road (panels, bins, vehicles) are not.  The ground is ``ground`` (per cell, e.g. the
    final TIN, shifted by the median height offset of the pavement) where finite, else the local pavement height."""
    import cv2

    cfg = marking_settings(settings)
    area = np.asarray(valid, bool) & np.asarray(pavement, bool)
    colour = np.zeros(area.shape, dtype=np.uint8)
    if area.sum() < 50:
        return np.zeros(area.shape, dtype=bool), colour
    lab = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lightness, a_star, b_star = lab[..., 0] * (100.0 / 255.0), lab[..., 1] - 128.0, lab[..., 2] - 128.0
    chroma = np.hypot(a_star, b_star)
    hue = np.degrees(np.arctan2(b_star, a_star)) % 360.0
    window = float(cfg["background_m"])
    white = (lightness - _local_median(lightness, area, cell, window) > float(cfg["white_contrast"])) & (chroma <= float(cfg["white_max_chroma"]))
    lo, hi = (float(v) for v in cfg["yellow_hue_deg"])
    yellow = ((b_star - _local_median(b_star, area, cell, window) > float(cfg["yellow_contrast"])) & (b_star >= float(cfg["yellow_min_b"]))
              & (hue >= lo) & (hue <= hi))
    from samcloud.environment.road_paint import paint_tones

    tones = paint_tones(rgb)
    white &= tones == 1
    yellow &= tones == 2
    vivid = (tones >= 3) & (chroma - _local_median(chroma, area, cell, window) >= 18)
    mask = (white | yellow | vivid) & area
    if height is not None:
        z = np.asarray(height, dtype=np.float32)
        flat_area = area & np.isfinite(z)
        if flat_area.any():
            reference = None
            if ground is not None:
                g = np.asarray(ground, dtype=np.float32)
                known = flat_area & np.isfinite(g)
                if known.any():  # the ortho height and the ground may differ by a constant (frame / upper-point percentile)
                    reference = g + float(np.median(z[known] - g[known]))
            local = None
            if reference is None or not np.isfinite(reference[flat_area]).all():
                local = _local_median(np.where(flat_area, z, 0.0).astype(np.float32), flat_area, cell, window)
            reference = local if reference is None else (np.where(np.isfinite(reference), reference, local) if local is not None else reference)
            mask &= np.isfinite(z) & (np.abs(z - reference) <= float(cfg["max_height_m"]))
    close_px = max(1, int(round(float(cfg["close_m"]) / cell)) | 1)
    if close_px > 1:
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8)).astype(bool) & area
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool) & area
    mask = _stands_out(mask, yellow | vivid, lightness, np.where(vivid, chroma, b_star), area, cell, cfg)
    colour[mask] = np.maximum(tones[mask], 1)
    return mask, colour


def _stands_out(mask: np.ndarray, yellow: np.ndarray, lightness: np.ndarray, b_star: np.ndarray, area: np.ndarray, cell: float,
                cfg: Mapping[str, Any]) -> np.ndarray:
    """Keep the paint parts that stand out from their whole surrounding: the median lightness (yellow parts: b*) of the
    part is ``surround_contrast`` above the upper quartile of the pavement in a ``surround_m`` ring around it.  The lit
    strip along a shadow edge is as light as the lit pavement beside it and is dropped; paint is lighter than both."""
    import cv2
    import scipy.ndimage as ndi

    labels, count = ndi.label(mask, structure=np.ones((3, 3), dtype=int))
    if not count:
        return mask
    radius = max(1, int(round(float(cfg["surround_m"]) / cell)))
    grown = cv2.dilate(labels.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))).astype(np.int32)
    ring = np.where((grown > 0) & ~mask & area, grown, 0)
    index = np.arange(1, count + 1)
    upper = lambda values: float(np.percentile(values, 75))  # noqa: E731
    is_yellow = np.asarray(ndi.mean(yellow, labels, index)) > 0.5
    part = np.where(is_yellow, ndi.median(b_star, labels, index), ndi.median(lightness, labels, index))
    around = np.where(is_yellow, ndi.labeled_comprehension(b_star, ring, index, upper, float, np.nan),
                      ndi.labeled_comprehension(lightness, ring, index, upper, float, np.nan))
    keep = np.concatenate(([False], ~(part - around < float(cfg["surround_contrast"]))))  # no ring (NaN): kept
    return mask & keep[labels]


def remove_object_paint(mask: np.ndarray, blocked: np.ndarray, max_share: float) -> tuple[np.ndarray, int]:
    """``mask`` without the ``blocked`` cells (vehicles, machines, material with their margin); a connected part lying
    more than ``max_share`` on them is removed completely.  Returns (mask, removed parts)."""
    import scipy.ndimage as ndi

    blocked = np.asarray(blocked, bool)
    if not blocked.any() or not mask.any():
        return mask, 0
    labels, count = ndi.label(mask, structure=np.ones((3, 3), dtype=int))
    share = np.bincount(labels[blocked], minlength=count + 1) / np.maximum(np.bincount(labels.ravel(), minlength=count + 1), 1)
    drop = np.flatnonzero(share > float(max_share))
    drop = drop[drop > 0]
    out = mask & ~blocked
    if len(drop):
        out &= ~np.isin(labels, drop)
    return out, int(len(drop))


def _fill_small_holes(mask: np.ndarray, max_cells: int) -> np.ndarray:
    import scipy.ndimage as ndi

    if max_cells <= 0:
        return mask
    holes = ndi.binary_fill_holes(mask) & ~mask
    labels, count = ndi.label(holes)
    if not count:
        return mask
    sizes = np.bincount(labels.ravel())
    small = sizes <= max_cells
    small[0] = False
    return mask | small[labels]


# --------------------------------------------------------------------------------------------------- vectorising
def _road_direction(point_xy: np.ndarray, road_edges: list[tuple[np.ndarray, np.ndarray, float]], search_m: float) -> float | None:
    """Direction (rad, mod pi) of the longest road edge segment within ``search_m`` of a point."""
    best, best_len = None, 0.0
    for a, b, length in road_edges:
        ab = b - a
        t = float(np.clip((point_xy - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
        if float(np.linalg.norm(a + t * ab - point_xy)) <= search_m and length > best_len:
            best, best_len = math.atan2(ab[1], ab[0]) % math.pi, length
    return best


def _road_edges(polygons: list, min_length: float = 2.0) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Long straight segments of the (simplified) road outlines."""
    edges = []
    for polygon in polygons:
        for part in getattr(polygon, "geoms", [polygon]):
            ring = np.asarray(part.simplify(0.3).exterior.coords, dtype=float)
            for a, b in zip(ring[:-1], ring[1:]):
                length = float(np.linalg.norm(b - a))
                if length >= min_length:
                    edges.append((a[:2], b[:2], length))
    return edges


def _snap_angle(angle: float, reference: float | None, snap_deg: float) -> tuple[float, str]:
    """``angle`` (rad, mod pi) snapped onto the road direction or its perpendicular."""
    if reference is None:
        return angle, "free"
    for target, name in ((reference, "parallel"), ((reference + math.pi / 2.0) % math.pi, "perpendicular")):
        diff = (angle - target + math.pi / 2.0) % math.pi - math.pi / 2.0
        if abs(math.degrees(diff)) <= snap_deg:
            return target, name
    return angle, "free"


def _iou(a, b) -> float:
    union = a.union(b).area
    return float(a.intersection(b).area / union) if union > 0 else 0.0


def _clean_ring(points: np.ndarray, min_spacing: float, min_angle_deg: float) -> np.ndarray:
    """TerraMark ring cleanup: vertices at least ``min_spacing`` apart and no needle (interior angle < ``min_angle_deg``)."""
    pts = [np.asarray(p, float) for p in points]
    kept = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - kept[-1]) >= min_spacing:
            kept.append(p)
    if len(kept) > 3 and np.linalg.norm(kept[-1] - kept[0]) < min_spacing:
        kept.pop()
    changed = True
    while changed and len(kept) > 3:
        changed = False
        for i in range(len(kept)):
            prev, here, nxt = kept[i - 1], kept[i], kept[(i + 1) % len(kept)]
            u, v = prev - here, nxt - here
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu < 1e-9 or nv < 1e-9 or math.degrees(math.acos(float(np.clip(u @ v / (nu * nv), -1.0, 1.0)))) < min_angle_deg:
                kept.pop(i)
                changed = True
                break
    return np.asarray(kept, dtype=float)


def _outline(polygon, cfg: Mapping[str, Any], *, start_m: float, max_points: int) -> np.ndarray | None:
    """Clean outline ring (no closing vertex) of a paint polygon (TerraMark guaranteed outline): Douglas-Peucker from
    ``start_m`` on, simplified as far as it keeps ``outline_min_iou`` with the paint (tolerance up to 0.2 m) and at most
    ``max_points`` vertices (further simplified until it has); then :func:`_clean_ring`."""
    from shapely.geometry import Polygon

    target = float(cfg["outline_min_iou"])
    best = None
    eps = float(start_m)
    while eps <= 1.0:
        simple = polygon.simplify(eps, preserve_topology=True)
        if simple.is_empty or simple.geom_type != "Polygon":
            break
        fits = best is not None and len(best.exterior.coords) - 1 <= max_points
        if fits and (eps > 0.2 or _iou(simple, polygon) < target):
            break
        best = simple
        eps *= 1.5
    if best is None:
        return None
    ring = _clean_ring(np.asarray(best.exterior.coords, float)[:-1], float(cfg["min_vertex_spacing_m"]), float(cfg["min_angle_deg"]))
    if len(ring) < 3:
        return None
    cleaned = Polygon(ring)
    if not cleaned.is_valid or cleaned.area <= 0:
        return np.asarray(best.exterior.coords, float)[:-1]
    return ring


def _triangle(contour_xy: np.ndarray, polygon) -> tuple[np.ndarray | None, float]:
    """Best 3-point fit of a paint polygon (minimum enclosing triangle or a 3-vertex Douglas-Peucker) and its IoU."""
    import cv2
    from shapely.geometry import Polygon

    candidates = []
    try:
        _area, tri = cv2.minEnclosingTriangle(contour_xy.astype(np.float32).reshape(-1, 1, 2))
        if tri is not None:
            candidates.append(tri.reshape(-1, 2).astype(float))
    except cv2.error:
        pass
    closed = contour_xy.astype(np.float32).reshape(-1, 1, 2)
    perimeter = float(cv2.arcLength(closed, True))
    for factor in np.linspace(0.02, 0.2, 10):
        approx = cv2.approxPolyDP(closed, float(factor) * perimeter, True).reshape(-1, 2)
        if len(approx) == 3:
            candidates.append(approx.astype(float))
            break
    best, best_iou = None, 0.0
    for tri in candidates:
        shape = Polygon(tri)
        if shape.is_valid and shape.area > 0:
            iou = _iou(shape, polygon)
            if iou > best_iou:
                best, best_iou = tri, iou
    return best, best_iou


def _arrow_like(t: np.ndarray, cell: float, cfg: Mapping[str, Any]) -> bool:
    """A head at one end of a narrow shaft (width profile along the main axis, 0.1 m bins): the widest bin lies in an
    outer 40 %, is ``arrow_head_ratio`` times wider than the shaft, the head is at least 25 % of the length long and
    narrows to a tip (a T or L corner of two lines has no tip)."""
    step = 0.1
    bins = np.floor((t - t.min()) / step).astype(int)
    count = int(bins.max()) + 1
    if count < 8:
        return False
    width = np.bincount(bins, minlength=count) * cell * cell / step  # filled width per bin
    if np.argmax(width) >= count / 2:  # look at the profile from the head end
        width = width[::-1]
    head = int(np.argmax(width))
    if head >= max(1, int(round(0.4 * count))):
        return False
    shaft_width = float(np.median(width[count // 2:]))
    if shaft_width <= 0 or shaft_width > float(cfg["band_max_width_m"]) or width[head] < float(cfg["arrow_head_ratio"]) * shaft_width:
        return False
    span = head
    while span + 1 < count and width[span + 1] >= 1.5 * shaft_width:
        span += 1
    tip = float(width[:2].mean())
    return (span + 1) >= 0.25 * count and tip <= 0.6 * float(width[head])


def _components(mask: np.ndarray, cell: float, cfg: Mapping[str, Any]):
    """Connected paint parts (pieces up to ``merge_gap_m`` apart joined): yields (region slices, part mask)."""
    import cv2
    import scipy.ndimage as ndi

    gap_px = int(math.ceil(float(cfg["merge_gap_m"]) / cell)) | 1
    joined = mask
    if gap_px > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap_px, gap_px))
        joined = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool) | mask
    labels, _count = ndi.label(joined, structure=np.ones((3, 3), dtype=int))
    for index, region in enumerate(ndi.find_objects(labels), start=1):
        if region is not None:
            yield region, (labels[region] == index) & mask[region]


_EIGHT = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _skeleton_paths(skeleton: np.ndarray, min_branch_px: float) -> tuple[list[list[tuple[int, int]]], set]:
    """Branches of a one-pixel skeleton between its end / junction pixels (pixel paths); spurs shorter than
    ``min_branch_px`` at a free end are dropped (TerraMark rest_skeleton_min_branch_m) and branches meeting at a pixel
    that then joins only two of them are chained into one.  Returns (paths, free end pixels)."""
    import scipy.ndimage as ndi

    sk = np.asarray(skeleton, bool)
    height, width = sk.shape
    degree = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant").astype(int) - 1
    node = sk & (degree != 2)

    def neighbours(p):
        return [(p[0] + dr, p[1] + dc) for dr, dc in _EIGHT if 0 <= p[0] + dr < height and 0 <= p[1] + dc < width and sk[p[0] + dr, p[1] + dc]]

    seen: set = set()
    pairs: set = set()
    paths: list[list[tuple[int, int]]] = []
    for start in zip(*np.nonzero(node)):
        start = (int(start[0]), int(start[1]))
        for q in neighbours(start):
            if node[q]:
                key = tuple(sorted((start, q)))
                if key not in pairs:
                    pairs.add(key)
                    paths.append([start, q])
                continue
            if q in seen:
                continue
            path, members, prev, cur = [start, q], {start, q}, start, q
            seen.add(q)
            while True:
                options = [p for p in neighbours(cur) if p != prev and p not in members]
                ends = [p for p in options if node[p]]
                if ends:
                    path.append(ends[0])
                    break
                options = [p for p in options if p not in seen]
                if not options:
                    break
                prev, cur = cur, options[0]
                path.append(cur)
                members.add(cur)
                seen.add(cur)
            paths.append(path)
    free = {p for p in zip(*np.nonzero(sk & (degree <= 1)))}
    free = {(int(r), int(c)) for r, c in free}
    clusters, _n = ndi.label(node & (degree >= 3), structure=np.ones((3, 3), dtype=int))  # adjacent junction pixels are one junction
    key = lambda p: ("j", int(clusters[p])) if clusters[p] else p  # noqa: E731
    paths = [p for p in paths if not (len(p) < min_branch_px and ((p[0] in free) != (p[-1] in free)))]  # spurs
    paths = [p for p in paths if not (clusters[p[0]] and key(p[0]) == key(p[-1]) and len(p) < 6)]  # inside a junction

    def ends_at(i):
        return {key(paths[i][0]), key(paths[i][-1])}

    def oriented(path, end, last):  # the path running into (last=True) or out of the junction ``end``
        forward = key(path[-1]) == end if last else key(path[0]) == end
        return path if forward else path[::-1]

    def away(path, end):  # unit direction from a path end into the path (over up to 15 pixels)
        pts = np.asarray(oriented(path, end, False), float)
        step = pts[min(len(pts) - 1, 15)] - pts[0]
        return step / max(float(np.linalg.norm(step)), 1e-9)

    merged = True
    while merged:  # a junction joining two branches only chains them; at a real junction the two branches continuing
        merged = False  # each other (within 30 deg) become one line
        at: dict = {}
        for i in range(len(paths)):
            for end in ends_at(i):
                at.setdefault(end, []).append(i)
        for end, idx in at.items():
            if len(idx) == 2:
                i, j = idx
            elif len(idx) >= 3:
                pairs_at = [(float(away(paths[i], end) @ away(paths[j], end)), i, j) for k, i in enumerate(idx) for j in idx[k + 1:]]
                pairs_at = [item for item in pairs_at if item[0] < -math.cos(math.radians(30.0))]
                if not pairs_at:
                    continue
                _cos, i, j = min(pairs_at)
            else:
                continue
            joined = oriented(paths[i], end, True) + oriented(paths[j], end, False)
            paths = [p for k, p in enumerate(paths) if k not in (i, j)] + [joined]
            merged = True
            break
    return paths, free


def _split_thin(sub: np.ndarray, origin: tuple[float, float], cell: float, part: dict[str, Any], cfg: Mapping[str, Any],
                edges: list) -> list[dict[str, Any]] | None:
    """TerraMark thin Rest bands (skeleton strip): a thin branched part (a line with parking stall lines, T / L / cross
    of lines) as centre-line pieces along its skeleton branches -- straight ones snapped to the road and ended on the
    axis they meet (junction), curved ones simplified.  None when the pieces do not explain the paint (text, symbols)."""
    import cv2
    from skimage.morphology import skeletonize

    from samcloud.outdoor_model.civil import douglas_peucker_3d

    import scipy.ndimage as ndi

    skeleton = skeletonize(sub)
    if not skeleton.any():
        return None
    # the line width from the skeleton (median distance to the paint edge), not area / length: a filled arrow head or
    # symbol is not explained by lines of the shaft width
    stroke = max(2.0 * float(np.median(ndi.distance_transform_edt(sub)[skeleton])) * cell, cell)
    paths, free = _skeleton_paths(skeleton, max(2.0, 0.3 / cell))
    paths = [p for p in paths if len(p) >= 2]
    if not paths or len(paths) > 24:
        return None
    x0, y0 = origin
    tolerance = max(float(cfg["simplify_m"]), 2.0 * cell)
    canvas = np.zeros(sub.shape, np.uint8)
    thick = max(3, int(round(stroke / cell)) + 2)
    lines = []
    for path in paths:
        rc = np.asarray(path, float)
        cv2.polylines(canvas, [rc[:, ::-1].astype(np.int32).reshape(-1, 1, 2)], False, 1, thick)
        xy = np.column_stack((x0 + (rc[:, 1] + 0.5) * cell, y0 - (rc[:, 0] + 0.5) * cell))
        line = douglas_peucker_3d(np.column_stack((xy, np.zeros(len(xy)))), tolerance)[:, :2]
        if len(line) >= 2 and float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()) >= 2.0 * cell:
            lines.append({"xy": line, "free": (tuple(path[0]) in free, tuple(path[-1]) in free)})
    lengths = [float(np.linalg.norm(np.diff(item["xy"], axis=0), axis=1).sum()) for item in lines]
    if not lines or max(lengths) < 1.0 or float((canvas.astype(bool) & sub).sum()) < 0.85 * float(sub.sum()):
        return None
    for item in lines:  # straight pieces: snapped to the road direction (turned about their middle)
        line = item["xy"]
        if len(line) == 2:
            mid = line.mean(axis=0)
            angle, _ = _snap_angle(math.atan2(*(line[1] - line[0])[::-1]) % math.pi, _road_direction(mid, edges, float(cfg["road_edge_search_m"])),
                                   float(cfg["parallel_snap_deg"]))
            d = np.array((math.cos(angle), math.sin(angle)))
            if float((line[1] - line[0]) @ d) < 0:
                d = -d
            half = 0.5 * float((line[1] - line[0]) @ d)
            item["xy"] = np.vstack((mid - half * d, mid + half * d))
        for end, index, inward in ((0, 0, 1), (1, -1, -2)):  # a free end lies half a stroke inside the paint
            if item["free"][end]:
                step = item["xy"][index] - item["xy"][inward]
                item["xy"][index] = item["xy"][index] + 0.5 * stroke * step / max(float(np.linalg.norm(step)), 1e-9)
    reach = 2.0 * stroke + 2.0 * cell
    straight = [item for item in lines if len(item["xy"]) == 2]
    for item in straight:  # an end near another straight piece ends on its axis (T / L junction)
        a, b = item["xy"]
        d = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
        for end in (0, 1):
            for other in straight:
                oa, ob = other["xy"]
                od = (ob - oa) / max(float(np.linalg.norm(ob - oa)), 1e-9)
                if other is item or abs(float(d @ od)) > math.cos(math.radians(30.0)):
                    continue
                normal = np.array((-od[1], od[0]))
                point = item["xy"][end]
                offset = float((point - oa) @ normal)
                along = float((point - oa) @ od)
                if abs(offset) <= reach and -reach <= along <= float(np.linalg.norm(ob - oa)) + reach and abs(float(d @ normal)) > 1e-9:
                    item["xy"][end] = point - offset / float(d @ normal) * d
                    break
    out = []
    for item in lines:
        line = item["xy"]
        length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        if length < float(cfg["min_length_m"]):
            continue
        axis = (line[-1] - line[0]) / max(float(np.linalg.norm(line[-1] - line[0])), 1e-9)
        mid = 0.5 * (line[0] + line[-1])
        out.append({**part, "xy": None, "polygon": None, "area": length * stroke, "length": length, "breadth": stroke, "stroke": stroke, "centre": mid,
                    "axis": axis, "angle": math.atan2(axis[1], axis[0]) % math.pi, "ends": line,
                    "reference": _road_direction(mid, edges, float(cfg["road_edge_search_m"])), "class": "Straight",
                    "shape": "segment" if len(line) == 2 else "polyline"})
    return out or None


def _paint_colour(sub: np.ndarray, region: tuple[slice, slice], image: Mapping[str, np.ndarray], cell: float, cfg: Mapping[str, Any]) -> bool:
    """Markierungsfarbe gate for the irregular parts (triangle, arrow, branched lines, rest): the pavement ring around the
    part (``paint_ring_m`` beyond a 0.15 m gap) is calm (lightness IQR <= ``texture_max_iqr``: no branch / leaf shadow
    pattern) and the part is road paint against it -- yellow (b* ``paint_yellow_contrast`` above the ring and at least
    ``yellow_min_b``) or white (grey, L* ``paint_white_contrast`` above the ring and ``paint_white_over_sun`` above the
    sunlit pavement level of the surrounding ``sun_window_m``: a sun gap in a shadow and a grey asphalt patch are neither)."""
    import cv2

    lightness, b_star, chroma, area = image["lightness"], image["b"], image["chroma"], image["area"]
    pad = int(math.ceil((float(cfg["paint_ring_m"]) + 0.15) / cell)) + 1
    r0, c0 = max(0, region[0].start - pad), max(0, region[1].start - pad)
    r1, c1 = min(lightness.shape[0], region[0].stop + pad), min(lightness.shape[1], region[1].stop + pad)
    full = np.zeros((r1 - r0, c1 - c0), np.uint8)
    full[region[0].start - r0:region[0].stop - r0, region[1].start - c0:region[1].stop - c0] = sub
    disk = lambda m: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(m / cell)) + 1,) * 2)  # noqa: E731
    near = cv2.dilate(full, disk(0.15)).astype(bool)
    ring = cv2.dilate(full, disk(0.15 + float(cfg["paint_ring_m"]))).astype(bool) & ~near & area[r0:r1, c0:c1]
    inside = full.astype(bool)
    if int(ring.sum()) < 10:
        return True
    l_ring = lightness[r0:r1, c0:c1][ring]
    q1, q2, q3 = np.percentile(l_ring, [25, 50, 75])
    if q3 - q1 > float(cfg["texture_max_iqr"]):
        return False
    l_part = float(np.median(lightness[r0:r1, c0:c1][inside]))
    b_part = float(np.median(b_star[r0:r1, c0:c1][inside]))
    yellow = b_part - float(np.median(b_star[r0:r1, c0:c1][ring])) >= float(cfg["paint_yellow_contrast"]) and b_part >= float(cfg["yellow_min_b"])
    lit = float(np.median(image["lit"][r0:r1, c0:c1][inside]))
    white = float(np.median(chroma[r0:r1, c0:c1][inside])) <= float(cfg["white_max_chroma"]) and         l_part - q2 >= float(cfg["paint_white_contrast"]) and l_part - lit >= float(cfg["paint_white_over_sun"])
    return bool(yellow or white)


def _classify(sub: np.ndarray, region: tuple[slice, slice], colour: np.ndarray, xmin: float, ymax: float, cell: float,
              cfg: Mapping[str, Any], edges: list, image: Mapping[str, np.ndarray] | None = None) -> list[dict[str, Any]]:
    """The measured and classified paint part(s) of one connected piece (TerraMark classes Straight / Triangle / Arrow /
    Rest); a thin branched piece may give several straight segments."""
    import cv2
    from shapely.geometry import Polygon

    area = float(sub.sum()) * cell * cell
    if area < float(cfg["min_area_m2"]):
        return []
    rows, cols = np.nonzero(sub)
    xy = np.column_stack((xmin + (cols + region[1].start + 0.5) * cell, ymax - (rows + region[0].start + 0.5) * cell))
    centre = xy.mean(axis=0)
    centred = xy - centre
    _s, _v, axes = np.linalg.svd(centred, full_matrices=False)
    major = axes[0]
    t, s = centred @ major, centred @ axes[1]
    length, breadth = float(t.max() - t.min()) + cell, float(s.max() - s.min()) + cell
    if length < float(cfg["min_length_m"]):
        return []
    mid = centre + major * 0.5 * float(t.max() + t.min()) + axes[1] * 0.5 * float(s.max() + s.min())
    votes = np.bincount(colour[region][sub], minlength=5)
    tone = ("white", "yellow", "blue", "red")[int(votes[1:5].argmax())]
    if tone in ("red", "blue"):
        image = None  # already tested against the local chroma, independent of brightness
    stroke = area / max(length, 1e-9)
    fill = area / max(length * breadth, 1e-9)
    part = {"xy": xy, "area": area, "length": length, "breadth": breadth, "stroke": stroke, "centre": mid, "axis": major,
            "colour": tone, "angle": math.atan2(major[1], major[0]) % math.pi,
            "reference": _road_direction(mid, edges, float(cfg["road_edge_search_m"]))}
    contours, hierarchy = cv2.findContours(sub.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    if (len(contours) == 1 and float(cfg["line_min_width_m"]) <= stroke <= float(cfg["band_max_width_m"])
            and length >= float(cfg["band_min_aspect"]) * stroke and fill >= float(cfg["band_min_fill"])):
        short = length < float(cfg["paint_gate_below_m"])  # a short blob-like band also passes the paint colour gate
        if short and image is not None and not _paint_colour(sub, region, image, cell, cfg):
            return []
        return [{**part, "class": "Straight", "shape": "band"}]
    curve = float(cfg["line_min_width_m"]) <= stroke <= float(cfg["line_max_width_m"]) and length >= float(cfg["line_min_ratio"]) * stroke \
        and breadth <= 2.5 * float(cfg["line_max_width_m"])
    if breadth > float(cfg["max_width_m"]) or area > float(cfg["max_fill_area_m2"]):
        return []
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(float)
    if len(contour) < 3:
        return []
    # the pixel outline (the contour runs through the outer cell centres: grown by half a cell to the cell edges)
    ring = np.column_stack((xmin + (contour[:, 0] + region[1].start + 0.5) * cell, ymax - (contour[:, 1] + region[0].start + 0.5) * cell))
    outer = max(range(len(contours)), key=lambda i: cv2.contourArea(contours[i]))
    holes = []
    for child, links in zip(contours, hierarchy[0]):
        if links[3] == outer and cv2.contourArea(child) * cell**2 >= 0.01:
            uv = child.reshape(-1, 2)
            holes.append(np.column_stack((xmin + (uv[:, 0] + region[1].start + 0.5) * cell,
                                          ymax - (uv[:, 1] + region[0].start + 0.5) * cell)))
    polygon = Polygon(ring, holes).buffer(0.5 * cell, join_style=2)
    if polygon.is_empty or polygon.geom_type != "Polygon":
        return []
    part["polygon"] = polygon
    if image is not None and not _paint_colour(sub, region, image, cell, cfg):  # no paint colour / textured shadow: only a line may stay
        return [{**part, "class": "Straight", "shape": "curve"}] if curve and length >= float(cfg["paint_gate_below_m"]) else []
    if polygon.interiors:
        return [{**part, "class": "Rest"}]
    if area <= float(cfg["triangle_max_area_m2"]):
        tri, iou = _triangle(np.asarray(polygon.exterior.coords, float)[:-1], polygon)
        if tri is not None and iou >= float(cfg["triangle_min_iou"]):
            return [{**part, "class": "Triangle", "triangle": tri}]
    lo_l, hi_l = (float(v) for v in cfg["arrow_length_m"])
    lo_a, hi_a = (float(v) for v in cfg["arrow_area_m2"])
    if float(cfg["line_min_width_m"]) <= stroke <= float(cfg["band_max_width_m"]):
        thin = _split_thin(sub, (xmin + region[1].start * cell, ymax - region[0].start * cell), cell, part, cfg, edges)
        if thin:
            return thin
    if lo_l <= length <= hi_l and lo_a <= area <= hi_a and _arrow_like(t, cell, cfg):
        return [{**part, "class": "Arrow"}]
    if curve:
        return [{**part, "class": "Straight", "shape": "curve"}]
    if length < float(cfg["rest_min_length_m"]):  # a small ragged blob (drain cover, stain) is no marking
        return []
    return [{**part, "class": "Rest"}]


def _parts(mask: np.ndarray, colour: np.ndarray, xmin: float, ymax: float, cell: float, cfg: Mapping[str, Any],
           edges: list, image: Mapping[str, np.ndarray] | None = None) -> list[dict[str, Any]]:
    """Classified paint parts.  Pieces up to ``merge_gap_m`` apart are joined only when together they form an arrow
    (TerraMark arrow reassembly: head and shaft); otherwise every piece stands alone."""
    import scipy.ndimage as ndi

    parts: list[dict[str, Any]] = []
    for region, sub in _components(mask, cell, cfg):
        pieces, count = ndi.label(sub, structure=np.ones((3, 3), dtype=int))
        if count > 1:
            joined = _classify(sub, region, colour, xmin, ymax, cell, cfg, edges, image)
            if len(joined) == 1 and joined[0]["class"] == "Arrow":
                parts.extend(joined)
                continue
            for k in range(1, count + 1):
                parts.extend(_classify(pieces == k, region, colour, xmin, ymax, cell, cfg, edges, image))
        else:
            parts.extend(_classify(sub, region, colour, xmin, ymax, cell, cfg, edges, image))
    return parts


def _union_groups(count: int, pairs: list[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(count))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for i in range(count):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _complete_zebra(group: list[dict[str, Any]], parts: list[dict[str, Any]], cfg: Mapping[str, Any]) -> int:
    """Zebra row (like the TerraMark triangle rows): every stripe slot of the crossing (one pitch apart, plus one slot on
    each side) gets one full stripe -- the stripes of the slot and the worn fragments lying in it are joined, a slot of
    fragments only when they cover 30 % of a stripe; stripes as long as the long ones, on the common skew line.
    Returns the number of slots rebuilt from more than one part; the joined parts get ``type="absorbed"``."""
    longest = max(group, key=lambda p: p["length"])
    d = np.asarray(longest["axis"], float)
    n = np.array((-d[1], d[0]))
    origin = np.asarray(longest["centre"], float)
    across = np.array([float((p["centre"] - origin) @ n) for p in group])
    base = float(across.min())
    for p in group:
        p["type"] = "zebra"
    steps = np.diff(np.sort(across))
    steps = steps[steps >= 0.5 * float(cfg["zebra_pitch_m"][0])]
    if not len(steps):
        return 0
    pitch = float(np.median(steps))
    length = float(np.percentile([p["length"] for p in group], 75))
    width = float(np.median([p["stroke"] for p in group]))
    slot_of = lambda a: int(round((a - base) / pitch))  # noqa: E731
    last = max(slot_of(a) for a in across)
    slots: dict[int, list[dict[str, Any]]] = {}
    for p, a in zip(group, across):
        slots.setdefault(slot_of(a), []).append(p)
    full = [p for p in group if p["length"] >= 0.8 * length]
    skew = np.polyfit([float((p["centre"] - origin) @ n) for p in full], [float((p["centre"] - origin) @ d) for p in full], 1) \
        if len(full) >= 2 else np.array([0.0, float(np.median([(p["centre"] - origin) @ d for p in group]))])
    members = {id(p) for p in group}
    for p in parts:
        if id(p) in members or p["class"] not in ("Straight", "Rest") or p.get("type") == "absorbed" or p["area"] > length * width:
            continue
        rel = np.asarray(p["centre"], float) - origin
        a, b = float(rel @ n), float(rel @ d)
        k = slot_of(a)
        if not -1 <= k <= last + 1 or abs(a - (base + k * pitch)) > 0.3 * pitch or abs(b - float(np.polyval(skew, a))) > 0.5 * length:
            continue
        slots.setdefault(k, []).append(p)
    rebuilt = 0
    for k, slot in slots.items():
        own = [p for p in slot if id(p) in members]
        if not own and sum(p["area"] for p in slot) < 0.3 * length * width:
            continue
        a = base + k * pitch
        ends = [float((p["centre"] - origin) @ d) + sign * 0.5 * p["length"] for p in own for sign in (-1.0, 1.0)]
        if ends and max(ends) - min(ends) >= 0.8 * length:  # a full stripe keeps its own ends
            lo, hi = min(ends), max(ends)
        else:
            centre_b = float(np.polyval(skew, a))
            lo, hi = centre_b - 0.5 * length, centre_b + 0.5 * length
        keep = own[0] if own else slot[0]
        keep.update({"centre": origin + 0.5 * (lo + hi) * d + a * n, "length": hi - lo, "breadth": width, "stroke": width, "axis": d,
                     "angle": math.atan2(d[1], d[0]) % math.pi, "class": "Straight", "shape": "band", "type": "zebra",
                     "area": sum(p["area"] for p in slot), "polygon": None})
        for p in slot:
            if p is not keep:
                p["type"] = "absorbed"
        rebuilt += int(len(slot) > 1 or not own)
    return rebuilt


def _assign_types(parts: list[dict[str, Any]], cfg: Mapping[str, Any]) -> dict[str, int]:
    """Types of the parts (``part["type"]``) from their class and the band groups; returns group counts."""
    for part in parts:
        part["type"] = {"Triangle": "triangle", "Arrow": "arrow", "Rest": "rest"}.get(part["class"], "line")
        part["orientation"] = _snap_angle(part["angle"], part["reference"], float(cfg["parallel_snap_deg"]))[1]
    bands = [p for p in parts if p["class"] == "Straight" and p["shape"] in ("band", "segment")]  # straight pieces form the groups
    max_angle = math.radians(float(cfg["group_angle_deg"]))

    def relation(a: dict, b: dict) -> tuple[float, float, float]:
        """(angle difference, offset across a's axis, offset along a's axis) of two bands."""
        diff = abs((a["angle"] - b["angle"] + math.pi / 2.0) % math.pi - math.pi / 2.0)
        delta = b["centre"] - a["centre"]
        normal = np.array((-a["axis"][1], a["axis"][0]))
        return diff, abs(float(delta @ normal)), abs(float(delta @ a["axis"]))

    def grouped(members: list[dict], accept) -> list[list[dict]]:
        pairs = [(i, j) for i in range(len(members)) for j in range(i + 1, len(members)) if accept(members[i], members[j])]
        return [[members[k] for k in group] for group in _union_groups(len(members), pairs)]

    counts = {"zebra_crossings": 0, "parking_rows": 0, "parking_spaces": 0}
    lo_w, hi_w = (float(v) for v in cfg["zebra_width_m"])
    lo_p, hi_p = (float(v) for v in cfg["zebra_pitch_m"])

    def zebra_pair(a, b):
        diff, across, along = relation(a, b)
        return diff <= max_angle and lo_p <= across <= 2.0 * hi_p and along <= 0.5 * max(a["length"], b["length"])  # a worn stripe may be missing

    stripes = [p for p in bands if p["shape"] == "band" and lo_w <= p["stroke"] <= hi_w and p["length"] >= 2.0 * p["stroke"]]
    for group in grouped(stripes, zebra_pair):
        if len(group) >= int(cfg["zebra_min_stripes"]):
            counts["zebra_crossings"] += 1
            counts["zebra_rebuilt"] = counts.get("zebra_rebuilt", 0) + _complete_zebra(group, parts, cfg)
    thin = [p for p in bands if p["type"] == "line" and p["stroke"] <= float(cfg["line_max_width_m"])]
    lo_g, hi_g = (float(v) for v in cfg["dash_gap_m"])
    offset = float(cfg["dash_offset_m"])

    centres = np.array([p["centre"] for p in parts if p["type"] != "absorbed"]).reshape(-1, 2)

    def dash_pair(a, b):
        diff, across, along = relation(a, b)
        gap = along - 0.5 * (a["length"] + b["length"])  # dashes keep a rhythm: the gap is at least half a dash (a worn line breaks shorter)
        if not (diff <= max_angle and across <= offset and lo_g <= gap <= hi_g and gap >= 0.5 * max(a["length"], b["length"])):
            return False
        sign = 1.0 if float((b["centre"] - a["centre"]) @ a["axis"]) >= 0 else -1.0
        middle = a["centre"] + sign * (0.5 * a["length"] + 0.5 * gap) * a["axis"]
        return not (np.linalg.norm(centres - middle, axis=1) <= max(0.5, 0.5 * gap)).any()  # the gap is empty (no cross / symbol in it)

    short = [p for p in thin if p["shape"] == "band" and p["length"] <= float(cfg["dash_max_length_m"])]  # a piece of a T / L is no dash
    collinear = {id(p) for group in grouped(short, dash_pair) if len(group) >= 2 for p in group}
    lo_l, hi_l = (float(v) for v in cfg["parking_length_m"])
    lo_p, hi_p = (float(v) for v in cfg["parking_pitch_m"])

    def parking_pair(a, b):
        diff, across, along = relation(a, b)
        return diff <= max_angle and lo_p <= across <= hi_p and along <= 0.5 * max(a["length"], b["length"])

    # lane dashes run with the road and repeat along it; stall separators stand side by side
    candidates = [p for p in thin if p["stroke"] <= float(cfg["parking_max_width_m"]) and lo_l <= p["length"] <= hi_l
                  and not (id(p) in collinear and p["orientation"] == "parallel")]
    for group in grouped(candidates, parking_pair):
        if len(group) >= int(cfg["parking_min_lines"]):
            counts["parking_rows"] += 1
            counts["parking_spaces"] += len(group) - 1
            for p in group:
                p["type"] = "parking"
    for p in short:
        if p["type"] == "line" and id(p) in collinear:
            p["type"] = "dash"
    for p in bands:
        if p["type"] == "line" and p["orientation"] == "perpendicular":
            p["type"] = "transverse"
    return counts


def _align_triangle_rows(parts: list[dict[str, Any]], cfg: Mapping[str, Any]) -> int:
    """TerraMark triangle rows: triangles chained within ``triangle_align_gap_m`` put their base edge (the edge along the
    row) onto the shared base line when it moves at most ``triangle_align_shift_m``.  Returns the aligned triangles."""
    triangles = [p for p in parts if p["type"] == "triangle"]
    if len(triangles) < 2:
        return 0
    centres = np.array([p["triangle"].mean(axis=0) for p in triangles])
    gap = float(cfg["triangle_align_gap_m"])
    pairs = [(i, j) for i in range(len(triangles)) for j in range(i + 1, len(triangles)) if np.linalg.norm(centres[i] - centres[j]) <= gap]
    aligned = 0
    for group in _union_groups(len(triangles), pairs):
        if len(group) < 2:
            continue
        pts = centres[group]
        direction = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)[2][0]
        bases = []
        for k in group:
            tri = triangles[k]["triangle"]
            edges = [(i, (i + 1) % 3) for i in range(3)]
            bases.append(max(edges, key=lambda e: abs(float((tri[e[1]] - tri[e[0]]) @ direction)) / max(float(np.linalg.norm(tri[e[1]] - tri[e[0]])), 1e-9)))
        mids = np.array([0.5 * (triangles[k]["triangle"][a] + triangles[k]["triangle"][b]) for k, (a, b) in zip(group, bases)])
        origin = mids.mean(axis=0)
        line = np.linalg.svd(mids - origin, full_matrices=False)[2][0] if len(group) >= 3 else direction
        for k, (a, b) in zip(group, bases):
            tri = triangles[k]["triangle"].copy()
            moved = [origin + float((tri[i] - origin) @ line) * line for i in (a, b)]
            if all(np.linalg.norm(m - tri[i]) <= float(cfg["triangle_align_shift_m"]) for m, i in zip(moved, (a, b))):
                tri[a], tri[b] = moved
                triangles[k]["triangle"] = tri
                aligned += 1
    return aligned


def _geometry(part: dict[str, Any], cfg: Mapping[str, Any], cell: float) -> dict[str, Any] | None:
    """The vector of a typed part: ``{"kind": "line"|"polygon", "xy", "width", "length", "orientation"}``."""
    from samcloud.outdoor_model.civil import douglas_peucker_3d

    snap = float(cfg["parallel_snap_deg"])
    if part["class"] == "Straight" and part["shape"] == "band":
        angle, orientation = _snap_angle(part["angle"], part["reference"], snap)
        d = np.array((math.cos(angle), math.sin(angle)))
        n = np.array((-d[1], d[0]))
        half_l = 0.5 * part["length"]
        mid = part["centre"]
        if part["stroke"] <= float(cfg["line_max_width_m"]):
            return {"kind": "line", "xy": np.vstack((mid - half_l * d, mid + half_l * d)), "width": part["stroke"],
                    "length": part["length"], "orientation": orientation}
        half_b = 0.5 * min(part["breadth"], float(cfg["band_max_width_m"]))
        points = np.array([mid - half_l * d - half_b * n, mid + half_l * d - half_b * n, mid + half_l * d + half_b * n, mid - half_l * d + half_b * n])
        return {"kind": "polygon", "xy": points, "width": 2.0 * half_b, "length": part["length"], "orientation": orientation}
    if part["class"] == "Straight" and part["shape"] in ("segment", "polyline"):  # a piece of a thin branched part
        return {"kind": "line", "xy": np.asarray(part["ends"], float), "width": part["stroke"], "length": part["length"],
                "orientation": _snap_angle(part["angle"], part["reference"], snap)[1] if part["shape"] == "segment" else "free"}
    if part["class"] == "Straight":  # curved thin band: centre line from the mean position in bins along the main axis
        xy = part["xy"]
        centred = xy - xy.mean(axis=0)
        t = centred @ part["axis"]
        step = max(0.1, 3 * cell)
        bins = np.floor((t - t.min()) / step).astype(int)
        pts = [xy[bins == b].mean(axis=0) for b in np.unique(bins) if (bins == b).sum() >= 2]
        if len(pts) < 2:
            return None
        line = douglas_peucker_3d(np.column_stack((np.asarray(pts), np.zeros(len(pts)))), float(cfg["simplify_m"]))[:, :2]
        return {"kind": "line", "xy": line, "width": part["stroke"], "length": float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()),
                "orientation": "free"}
    if part["class"] == "Triangle":
        return {"kind": "polygon", "xy": np.asarray(part["triangle"], float), "width": part["breadth"], "length": part["length"],
                "orientation": "free"}
    polygon = part["polygon"]
    rect = polygon.minimum_rotated_rectangle
    if part["class"] == "Rest" and rect.area > 0 and _iou(polygon, rect) >= float(cfg["rect_iou"]):  # a box (parking box, wide bar)
        corners = np.asarray(rect.exterior.coords, dtype=float)[:4]
        return {"kind": "polygon", "xy": corners, "width": part["breadth"], "length": part["length"], "orientation": "free"}
    ring = _outline(polygon, cfg, start_m=max(cell, 0.01), max_points=int(cfg["arrow_max_points" if part["class"] == "Arrow" else "outline_max_points"]))
    if ring is None:
        return None
    return {"kind": "polygon", "xy": ring, "width": part["breadth"], "length": part["length"], "orientation": "free"}


def vectorise(mask: np.ndarray, colour: np.ndarray, xmin: float, ymax: float, cell: float, settings: Mapping[str, Any] | None = None, *,
              road_polygons: list | None = None, stats: dict | None = None, image: Mapping[str, np.ndarray] | None = None) -> list[dict[str, Any]]:
    """Typed markings of a paint mask as ``{"kind": "line"|"polygon", "xy": (M, 2) local, "width", "length", "colour",
    "orientation", "type", "class", "area_m2"}``; ``stats`` receives the group counts (zebra crossings, parking spaces);
    ``image`` (``lightness``, ``b``, ``chroma``, ``area`` rasters) enables the paint colour gate (:func:`_paint_colour`)."""
    cfg = marking_settings(settings)
    mask = _fill_small_holes(np.asarray(mask, bool), int(float(cfg["fill_hole_m2"]) / (cell * cell)))
    parts = _parts(mask, colour, xmin, ymax, cell, cfg, _road_edges(list(road_polygons or [])), image)
    counts = _assign_types(parts, cfg)
    counts["triangles_aligned"] = _align_triangle_rows(parts, cfg)
    if stats is not None:
        stats.update(counts)
    out: list[dict[str, Any]] = []
    for part in parts:
        if part["type"] == "absorbed":
            continue
        geom = _geometry(part, cfg, cell)
        if geom is None or len(geom["xy"]) < (3 if geom["kind"] == "polygon" else 2):
            continue
        out.append({**geom, "footprint": part.get("polygon"), "width": round(float(geom["width"]), 3), "length": round(float(geom["length"]), 3), "colour": part["colour"],
                    "type": part["type"], "class": part["class"], "area_m2": round(part["area"], 3)})
    return out


# -------------------------------------------------------------------------------------------------------- entry
def ortho_marking_features(ortho, pavement_polygons: list, settings: Mapping[str, Any] | None = None, *,
                           height: Callable[[np.ndarray], np.ndarray] | None = None, existing: list | None = None,
                           objects: list | None = None, report: dict | None = None) -> list:
    """:class:`~samcloud.outdoor_model.civil.MarkingFeature` list from the colour ortho on the pavement ``kinds``.

    ``height(xy)`` gives the ground (the final TIN): the flat-paint test and the start height of the vertices (the
    builder puts them on the final TIN anyway); ``objects`` are footprint polygons of movable objects (vehicles,
    machines, material) where no marking may lie; ``existing`` point markings (class 82) win over an ortho marking at
    the same place.
    """
    from shapely.geometry import LineString, Polygon

    from samcloud.drone.contracts import Evidence
    from samcloud.outdoor_model.civil import MarkingFeature

    cfg = marking_settings(settings)
    info = report if report is not None else {}
    if ortho is None:
        info["reason"] = "no colour ortho"
        return []
    kinds = {str(k) for k in cfg["kinds"]}
    polygons = [p.polygon for p in pavement_polygons if getattr(p, "kind", "") in kinds]
    if not polygons:
        info["reason"] = f"no pavement of kind {sorted(kinds)}"
        return []
    xmin, ymax, cell, shape = float(ortho.xmin), float(ortho.ymax), float(ortho.cell), ortho.shape
    pavement = _pavement_mask(polygons, xmin, ymax, cell, shape, float(cfg["edge_margin_m"]))
    surface = getattr(ortho, "height", None)
    ground = None
    if height is not None and surface is not None:
        try:
            ground = _ground_raster(height, xmin, ymax, cell, shape)
        except Exception as exc:  # noqa: BLE001 - the local pavement height is the reference then
            LOGGER.warning("ortho markings: ground raster failed (%s); local pavement height used", exc)
    mask, colour = paint_mask(ortho.rgb, ortho.valid, pavement, cell, cfg, height=surface, ground=ground)
    removed = 0
    if objects:
        blocked = _pavement_mask(list(objects), xmin, ymax, cell, shape, -float(cfg["object_margin_m"]))
        mask, removed = remove_object_paint(mask, blocked, float(cfg["object_max_share"]))
    groups: dict = {}
    import cv2

    lab = cv2.cvtColor(np.ascontiguousarray(ortho.rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    image = {"lightness": lab[..., 0] * (100.0 / 255.0), "b": lab[..., 2] - 128.0, "chroma": np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0),
             "area": np.asarray(ortho.valid, bool) & pavement}
    image["lit"] = _lit_level(image["lightness"], image["area"], cell, float(cfg["sun_window_m"]))
    del lab
    found = vectorise(mask, colour, xmin, ymax, cell, cfg, road_polygons=polygons, stats=groups, image=image)
    taken = []
    for item in existing or ():
        pts = np.asarray(getattr(item, "points", ()), dtype=float)
        if getattr(item, "status", "ok") != "rejected" and len(pts) >= 2:
            geom = Polygon(pts[:, :2]) if getattr(item, "closed", False) and len(pts) >= 3 else LineString(pts[:, :2])
            taken.append(geom.buffer(float(cfg["dedupe_m"])))
    features: list = []
    duplicates = 0
    for number, item in enumerate(found):
        xy = np.asarray(item["xy"], dtype=float)
        geom = Polygon(xy) if item["kind"] == "polygon" else LineString(xy)
        if any(geom.intersects(area) for area in taken):
            duplicates += 1
            continue
        z = np.asarray(height(xy), dtype=float).reshape(-1) if height is not None else np.zeros(len(xy))
        z = np.where(np.isfinite(z), z, 0.0)
        evidence = Evidence(points=0, notes={"source": "ortho", "colour": item["colour"], "orientation": item["orientation"],
                                             "area_m2": item["area_m2"], "length_m": item["length"], "type": item["type"],
                                             "terramark_class": item["class"]})
        features.append(MarkingFeature(10000 + number, item["kind"], np.column_stack((xy, z)), item["kind"] == "polygon",
                                       width=float(item["width"]) if item["kind"] == "line" else None, evidence=evidence,
                                       footprint=item.get("footprint")))
    types: dict[str, dict[str, float]] = {}
    for f in features:
        row = types.setdefault(str(f.evidence.notes["type"]), {"count": 0, "length_m": 0.0, "area_m2": 0.0})
        row["count"] += 1
        row["length_m"] = round(row["length_m"] + float(f.evidence.notes.get("length_m", 0.0)), 2)
        row["area_m2"] = round(row["area_m2"] + float(f.evidence.notes.get("area_m2", 0.0)), 2)
    info.update({"found": len(found), "markings": len(features), "duplicates_of_points": duplicates,
                 "lines": sum(1 for f in features if f.kind == "line"), "polygons": sum(1 for f in features if f.kind == "polygon"),
                 "length_m": round(sum(float(f.evidence.notes.get("length_m", 0.0)) for f in features if f.kind == "line"), 2),
                 "area_m2": round(sum(float(f.evidence.notes.get("area_m2", 0.0)) for f in features), 2),
                 "types": types, **groups, "removed_on_objects": removed, "ground_reference": ground is not None,
                 "max_vertices": max((len(f.points) for f in features), default=0),
                 "paint_cells": int(mask.sum()), "pavement_cells": int(pavement.sum())})
    return features


def marking_checks(elements: list, surface: Callable[[np.ndarray], np.ndarray] | None, pavement: Any, *, tolerance_m: float = 0.05) -> dict[str, Any]:
    """Marking elements: vertices below the road surface (must be 0) and markings outside the pavement (must be 0)."""
    from shapely.geometry import LineString, Polygon

    below = outside = total = 0
    lowest = None
    for element in elements:
        if type(element).__name__ != "MarkingElement":
            continue
        total += 1
        pts = np.asarray(element.params.points, dtype=float).reshape(-1, 3)
        if surface is not None and len(pts):
            ground = np.asarray(surface(pts[:, :2]), dtype=float).reshape(-1)
            gap = pts[:, 2] - ground
            gap = gap[np.isfinite(gap)]
            if len(gap):
                lowest = float(gap.min()) if lowest is None else min(lowest, float(gap.min()))
                below += int((gap < 0.0).any())
        if pavement is not None and len(pts) >= 2:
            geom = Polygon(pts[:, :2]) if element.params.closed and len(pts) >= 3 else LineString(pts[:, :2])
            if not pavement.buffer(tolerance_m).covers(geom):
                outside += 1
    return {"markings": total, "below_road": below, "outside_pavement": outside,
            "min_lift_m": round(lowest, 4) if lowest is not None else None}


__all__ = ["DEFAULT_MARKINGS", "MARKING_TYPES", "marking_checks", "marking_settings", "marking_type_label", "ortho_marking_features",
           "paint_mask", "remove_object_paint", "vectorise"]
