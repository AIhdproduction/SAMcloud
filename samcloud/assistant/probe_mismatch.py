# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Root-cause probe of a mismatch: which face / edge of which element is off, by how much and where.

``probe_mismatch`` is a read-only tool of every provider (the same schema for Ollama, the Claude subscription and the
API providers).  For a photo hotspot, a failing check or a named element it measures the element's outline edges
(facades of a building, sides of a wall, fence, curb, pavement ...) against the points, and adds what the depth maps
(colmap_stereo / aligned priors) and the photo labels (SAM masks: silhouette and the signed photo corrections of the
realism state) say about the same element:

``building-1 east facade 0.28 m outside the wall points, 86 % of the face`` ->
``{"element": "building-1", "face": "east facade", "offset_m": 0.28, "side": "outside", "angle_deg": 1.4,
"coverage": 0.86, ...}``.

Method (generic, every element with an outline; drone, 360 deg outdoor, 360 deg indoor): per outline edge the points in
a band of +-``band`` m around it (along the edge only) are projected on the edge normal; the densest 5 cm layer next to
the edge is the measured surface (roof / floor points behind the edge are spread thin, a facade or wall is a peak).
``offset_m`` = model edge minus measured surface along the outward normal (positive = the model is outside the points),
``angle_deg`` = angle between the edge and the line fitted to the surface points, ``coverage`` = share of the edge
length (0.5 m bins) with surface points.  Nothing is changed; the result names concrete numbers for the next edit.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any, Iterable

import numpy as np

LOGGER = logging.getLogger(__name__)

TOOL = "probe_mismatch"
BAND_M = 1.0  # points within this distance of an edge (perpendicular) belong to it
SLAB_M = 0.15  # half width of the measured surface layer around its peak
BIN_ALONG_M = 0.5  # coverage bins along an edge
HIST_BIN_M = 0.05
MIN_POINTS = 12  # surface points an edge needs for a measurement
MIN_EDGE_M = 0.6  # shorter edges are skipped (corners of a simplified outline)
MAX_EDGES = 16  # edges reported per element (the worst first)
MAX_ELEMENTS = 6  # elements of one call (a failing check can name many)
GROUND_CLASSES = (2, 11, 71, 73, 82, 83)  # outdoor LAS codes that are never a wall / object surface
OFFSET_REPORT_M = 0.05  # smaller offsets count as "on the points"
COMPASS = ("east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east")


# ------------------------------------------------------------------------------------------------------- geometry
def compass_name(normal: Iterable[float]) -> str:
    nx, ny = (float(value) for value in list(normal)[:2])
    azimuth = (math.degrees(math.atan2(ny, nx)) + 360.0) % 360.0
    return COMPASS[int(((azimuth + 22.5) % 360.0) // 45.0)]


def _signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _peak(values: np.ndarray) -> float | None:
    """The densest layer of the signed distances (5 cm bins, lightly smoothed); ties go to the layer nearest 0."""
    if len(values) < MIN_POINTS:
        return None
    edges = np.arange(-BAND_M, BAND_M + HIST_BIN_M, HIST_BIN_M)
    hist, _ = np.histogram(values, bins=edges)
    smooth = np.convolve(hist, np.ones(3) / 3.0, mode="same")
    centres = (edges[:-1] + edges[1:]) / 2.0
    best = float(np.max(smooth))
    if best <= 0:
        return None
    candidates = np.where(smooth >= 0.9 * best)[0]
    index = int(candidates[np.argmin(np.abs(centres[candidates]))])
    near = values[np.abs(values - centres[index]) <= SLAB_M]
    return float(np.median(near)) if len(near) else float(centres[index])


def face_offsets(ring_xy: Iterable[Iterable[float]], points_xyz: np.ndarray, *, kind: str = "",
                 z_range: tuple[float, float] | None = None, band: float = BAND_M,
                 compass: bool = True) -> list[dict[str, Any]]:
    """Per outline edge of ``ring_xy`` (metres): the measured surface of ``points_xyz`` (metres) against the edge.

    Rows ``{"edge", "face", "length_m", "points", "offset_m", "side", "angle_deg", "coverage", "outside_share"}``
    (edges without enough surface points: ``points`` and ``note`` only), the largest |offset| first."""
    ring = np.asarray([[float(p[0]), float(p[1])] for p in ring_xy], dtype=float)
    if len(ring) >= 2 and np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]
    if len(ring) < 2:
        return []
    pts = np.asarray(points_xyz, dtype=float).reshape(-1, 3)
    if z_range is not None and len(pts):
        low, high = float(min(z_range)), float(max(z_range))
        pts = pts[(pts[:, 2] >= low - 0.2) & (pts[:, 2] <= high + 0.2)]
    ccw = _signed_area(ring) >= 0.0 if len(ring) >= 3 else True
    word = "facade" if kind == "building" else "side"
    rows: list[dict[str, Any]] = []
    count = len(ring) if len(ring) >= 3 else 1
    for index in range(count):
        p0, p1 = ring[index], ring[(index + 1) % len(ring)]
        vector = p1 - p0
        length = float(np.linalg.norm(vector))
        if length < MIN_EDGE_M:
            continue
        direction = vector / length
        normal = np.array([direction[1], -direction[0]]) if ccw else np.array([-direction[1], direction[0]])
        name = f"{compass_name(normal)} {word}" if compass else f"{word} {index + 1}"
        row: dict[str, Any] = {"edge": index + 1, "face": name, "length_m": round(length, 2)}
        if not len(pts):
            row.update(points=0, note="no points near this edge")
            rows.append(row)
            continue
        rel = pts[:, :2] - p0
        along = rel @ direction
        across = rel @ normal
        near = (along >= 0.0) & (along <= length) & (np.abs(across) <= band)
        values = across[near]
        row["points"] = int(near.sum())
        peak = _peak(values)
        if peak is None:
            row["note"] = "too few points near this edge for a measurement"
            rows.append(row)
            continue
        slab = near & (np.abs(across - peak) <= SLAB_M)
        bins = max(1, int(math.ceil(length / BIN_ALONG_M)))
        hit = np.unique(np.clip((along[slab] / length * bins).astype(int), 0, bins - 1))
        coverage = float(len(hit)) / float(bins)
        angle = 0.0
        surface = pts[slab][:, :2]
        if len(surface) >= MIN_POINTS:
            centred = surface - surface.mean(axis=0)
            _u, _s, vt = np.linalg.svd(centred, full_matrices=False)
            axis = vt[0]
            angle = math.degrees(math.acos(min(1.0, abs(float(axis @ direction)))))
        offset = -peak  # model edge relative to the measured surface along the outward normal
        side = "on the points" if abs(offset) < OFFSET_REPORT_M else ("outside" if offset > 0 else "inside")
        outside = float(np.mean(values > peak + SLAB_M)) if len(values) else 0.0
        row.update(offset_m=round(offset, 3), side=side, angle_deg=round(angle, 1), coverage=round(coverage, 2),
                   outside_share=round(outside, 2))
        rows.append(row)
    rows.sort(key=lambda item: -abs(float(item.get("offset_m") or 0.0)) * (0.3 + float(item.get("coverage") or 0.0)))
    return rows[:MAX_EDGES]


def finding_text(element_id: str, row: dict[str, Any]) -> str:
    """``building-1 east facade 0.28 m outside the wall points, 86 % of the face`` (one line per measured edge)."""
    if row.get("offset_m") is None:
        return f"{element_id} {row.get('face')}: {row.get('note') or 'not measured'}"
    what = "the wall points" if "facade" in str(row.get("face")) else "its points"
    coverage = f"{int(round(100 * float(row.get('coverage') or 0.0)))} % of the face"
    if row.get("side") == "on the points":
        text = f"{element_id} {row['face']} on {what} ({abs(float(row['offset_m'])):.2f} m), {coverage}"
    else:
        text = f"{element_id} {row['face']} {abs(float(row['offset_m'])):.2f} m {row['side']} {what}, {coverage}"
    if float(row.get("angle_deg") or 0.0) >= 2.0:
        text += f", turned {float(row['angle_deg']):.1f} deg against the points"
    return text


# --------------------------------------------------------------------------------------------------------- inputs
def _kind(row: dict[str, Any]) -> str:
    return str(row.get("type") or row.get("kind") or "")


def _element_row(domain: Any, model: Any, element_id: str) -> dict[str, Any] | None:
    try:
        for row in domain.element_list(model=model):
            if isinstance(row, dict) and str(row.get("id")) == str(element_id):
                return row
    except Exception:  # noqa: BLE001
        return None
    return None


def _outdoor_points(cloud: Any, ring: np.ndarray, kind: str) -> np.ndarray:
    from samcloud.assistant.domains.outdoor_cloud import Region

    x0, y0 = ring.min(axis=0) - BAND_M
    x1, y1 = ring.max(axis=0) + BAND_M
    xyz, classes = cloud.select(Region(box=(float(x0), float(x1), float(y0), float(y1))))
    if not len(xyz):
        return np.zeros((0, 3))
    keep = ~np.isin(np.asarray(classes), np.asarray(GROUND_CLASSES))
    if kind == "building":
        keep &= ~np.isin(np.asarray(classes), np.asarray((3, 4, 5, 94, 95)))  # vegetation in front of a facade
    return np.asarray(xyz)[keep]


def _indoor_points(cloud: Any, ring_m: np.ndarray) -> np.ndarray:
    """The points around an indoor outline (plan metres, floor-relative z)."""
    x0, y0 = ring_m.min(axis=0) - BAND_M
    x1, y1 = ring_m.max(axis=0) + BAND_M
    index = cloud.select({"x": [float(x0), float(x1)], "y": [float(y0), float(y1)]})  # plan metres
    return np.asarray(cloud.xyz_m(index), dtype=float).reshape(-1, 3)


def probe_element(ctx: Any, element_id: str, *, depth: Any = None, holder: Any = None) -> dict[str, Any]:
    """The probe of one element of the turn's model (see the module doc)."""
    domain = getattr(ctx, "domain", None)
    model = ctx.proposal.plan
    outdoor = str(getattr(domain, "kind", "") or "") == "outdoor"
    row = _element_row(domain, model, element_id) if domain is not None else None
    kind = _kind(row or {})
    out: dict[str, Any] = {"element": element_id, "type": kind or None}
    try:
        rings = domain.outline({"type": "element", "id": element_id,
                                "kind": "opening" if kind in ("door", "window", "passage") else kind}, model)
    except Exception as error:  # noqa: BLE001
        rings = []
        out["note"] = f"no outline ({type(error).__name__})"
    if not rings:
        out.setdefault("note", "the element has no outline to measure (unknown id or a point element)")
        return out
    cloud = ctx.cloud_or_none() if callable(getattr(ctx, "cloud_or_none", None)) else None
    faces: list[dict[str, Any]] = []
    if cloud is None:
        out["points"] = "no point cloud"
    else:
        for ring in rings[:3]:
            ring_np = np.asarray(ring, dtype=float)
            try:
                if outdoor:
                    z_range = None
                    try:
                        found = domain.z_range({"type": "element", "id": element_id}, model)
                        if found is not None:
                            from samcloud.assistant.domains.outdoor_scene import origin_offset

                            dz = float(origin_offset(model)[2])
                            z_range = (float(found[0]) - dz, float(found[1]) - dz)
                    except Exception:  # noqa: BLE001 - measured without a height range
                        z_range = None
                    pts = _outdoor_points(cloud, ring_np, kind)
                    faces += face_offsets(ring_np, pts, kind=kind, z_range=z_range)
                else:
                    pts = _indoor_points(cloud, ring_np)  # the indoor outline is in plan metres already
                    faces += face_offsets(ring_np, pts, kind=kind, compass=False)
            except Exception as error:  # noqa: BLE001 - one ring failing keeps the others
                LOGGER.info("probe_mismatch: %s not measured (%s)", element_id, type(error).__name__)
    measured = [face for face in faces if face.get("offset_m") is not None]
    measured.sort(key=lambda item: -abs(float(item["offset_m"])) * (0.3 + float(item.get("coverage") or 0.0)))
    out["faces"] = measured[:MAX_EDGES] or faces[:4]
    out["findings"] = [finding_text(element_id, face) for face in measured[:4]] or (
        [finding_text(element_id, faces[0])] if faces else [])
    if depth is not None and getattr(depth, "available", False):
        try:
            row_depth = depth.measure(model, element_id)
            if row_depth is not None:
                out["depth"] = {key: row_depth.get(key) for key in ("score", "views_used", "offset_m", "median_abs_m",
                                                                    "reason") if row_depth.get(key) is not None}
        except Exception as error:  # noqa: BLE001
            out["depth"] = {"error": type(error).__name__}
    if holder is not None:
        try:
            from samcloud.assistant import review_visual

            photo = review_visual.realism_row(holder, element_id)
            if photo is not None:
                out["photo"] = photo  # silhouette vs the photo labels (SAM masks) and the signed corrections
        except Exception:  # noqa: BLE001
            pass
    out["next"] = _advice(out)
    return out


def _advice(probe: dict[str, Any]) -> str:
    faces = [face for face in probe.get("faces") or [] if face.get("offset_m") is not None]
    if not faces:
        return "no measurable edge: judge from the photos and the dossier"
    worst = faces[0]
    if abs(float(worst["offset_m"])) < OFFSET_REPORT_M and float(worst.get("angle_deg") or 0) < 2.0:
        return "the outline sits on its points: a mismatch in the photos is height / roof / occlusion, not the outline"
    move = -float(worst["offset_m"])
    return (f"move the {worst['face']} by {move:+.2f} m along its outward normal"
            + (f" and turn it {float(worst['angle_deg']):.1f} deg" if float(worst.get("angle_deg") or 0) >= 2.0 else "")
            + "; run check_edit before applying it")


def _ids_of(ctx: Any, arguments: dict[str, Any], failing: list[dict[str, Any]] | None, holder: Any) -> tuple[list[str], str]:
    element_id = str(arguments.get("element_id") or "").strip()
    if element_id:
        return [element_id], "element"
    check = str(arguments.get("check_id") or "").strip()
    if check:
        for row in failing or []:
            if str(row.get("id")) == check:
                return [str(item) for item in row.get("element_ids") or []][:MAX_ELEMENTS], f"check {check}"
        return [], f"check {check} is not failing (or unknown)"
    hotspot = arguments.get("hotspot")
    if hotspot not in (None, "") and holder is not None:
        try:
            from samcloud.assistant import review_visual

            rows = review_visual.hotspot_rows(holder, 40)
            number = int(hotspot)
            if 1 <= number <= len(rows) and rows[number - 1].get("element_id"):
                return [str(rows[number - 1]["element_id"])], f"hotspot {number}"
        except Exception:  # noqa: BLE001
            pass
        return [], f"hotspot {hotspot} unknown"
    return [], "give element_id, check_id or hotspot"


class ProbeTool:
    """The ``probe_mismatch`` tool of one review (``failing`` = the failing check rows, ``depth`` = the review's
    DepthJudge; both optional)."""

    def __init__(self, failing: list[dict[str, Any]] | None = None, depth: Any = None) -> None:
        self.failing = list(failing or [])
        self.depth = depth
        self.calls = 0

    def spec(self, lean: bool = False) -> dict[str, Any]:
        description = ("Read-only root-cause probe: for an element, a failing check or a photo hotspot (number of "
                       "mismatch_hotspots) it names the face / edge that is off, the offset in m (outside / inside "
                       "the points), the angle in deg and the covered share, plus depth-map and photo-label numbers. "
                       "Use it BEFORE an edit to know what to move and by how much.")
        if lean:
            description = "Which face of an element is off and by how many m (before an edit)."
        return {"name": TOOL, "description": description,
                "parameters": {"type": "object", "properties": {
                    "element_id": {"type": "string"}, "check_id": {"type": "string",
                        "description": "Exact failing quality id, not a numbered CAD QA rule. Otherwise use element_id."},
                    "hotspot": {"type": "integer"}}}}

    def handler(self, ctx: Any, call: Any) -> Any:
        from samcloud.assistant.tools import ToolResult, compact

        self.calls += 1
        arguments = call.arguments if isinstance(call.arguments, dict) else {}
        holder = None
        try:
            from samcloud.assistant import review_visual

            holder = review_visual.holder_for_ctx(ctx)
        except Exception:  # noqa: BLE001
            holder = None
        ids, source = _ids_of(ctx, arguments, self.failing, holder)
        if not ids:
            check = str(arguments.get("check_id") or "").strip()
            row = next((item for item in self.failing if item.get("id") == check), None)
            if row is not None:
                return ToolResult(json.dumps({"source": source, "probes": [], "details": row.get("details", ""),
                                              "next": "No individual elements were reported. Give element_id to probe one."}))
            available = [item["id"] for item in self.failing if item.get("element_ids") and item.get("id")]
            return ToolResult(json.dumps({"error": source, "available_checks": available[:12],
                                          "hint": "Use an available quality check or an element_id from list_elements. "
                                                  "Numbered CAD QA rules are not quality check ids."}),
                              [], True, "assistant.agent.tool_failed")
        depth = self.depth() if callable(self.depth) else self.depth
        probes = [probe_element(ctx, element_id, depth=depth, holder=holder) for element_id in ids[:MAX_ELEMENTS]]
        payload = {"source": source, "probes": probes}
        return ToolResult(json.dumps(compact(payload, digits=3, max_list=16), ensure_ascii=False), [])


__all__ = ["ProbeTool", "TOOL", "compass_name", "face_offsets", "finding_text", "probe_element"]
