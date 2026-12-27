# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A separated building keeps its walls unless the new ones are as good (``buildings.separation``).

A building the separation changed (it got its roof overhang back, gave one away or ends at a higher neighbour) is also
built as before.  The new walls are kept only when they lie on the measured facade points as well as the ones before and
carry every measured window; else the walls before are used below the new roof.  An annex too narrow or too small once
the neighbour's overhang is gone is built all the same: what was a building stays one.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon

from samcloud.buildings.separation import MIN_ANNEX_M2, bridged, ground_footprint, largest_part, with_overhang
from samcloud.drone.contracts import BUILDING, GROUND, PointSet, ROOF_FLAT, ROOF_INCLINED, WINDOW

logger = logging.getLogger(__name__)

ANNEX_LIMITS = {"min_width_m": 1.0, "min_area_m2": MIN_ANNEX_M2}  # of a building that was one before the overhang above it went to its house
MAX_FIT_LOSS = 0.04   # share of the wall length that may lie worse on the facade points (noise of the comparison)
MAX_ROOF_LOSS_M = 0.05  # the roof may miss the measured roof by this much more (90th percentile) ...
MAX_ROOF_LOSS_SHARE = 0.1  # ... or by this share of a distance that is large already (a tree over the roof)
ON_FACADE_M, OFF_FACADE_M = 0.25, 0.7


def wall_fit(ground, xy: np.ndarray, border=None) -> tuple[float, float] | None:
    """Shares of the wall length of ``ground`` within ``ON_FACADE_M`` of the facade points ``xy`` and farther than
    ``OFF_FACADE_M`` from them; walls at a neighbour (``border``) show no facade and do not count."""
    if ground.is_empty or len(xy) < 100:
        return None
    spots = np.array([part.exterior.interpolate(s).coords[0] for part in getattr(ground, "geoms", [ground]) for s in np.arange(0.0, part.exterior.length, 0.25)])
    if border is not None and not border.is_empty:
        spots = spots[shapely.distance(border, shapely.points(spots)) > 0.3]
    if len(spots) < 8:
        return None
    distance = cKDTree(xy).query(spots)[0]
    return float((distance < ON_FACADE_M).mean()), float((distance > OFF_FACADE_M).mean())


def facade_points(context: PointSet, model) -> np.ndarray:
    """Plan positions of the facade points around ``model`` between one metre above the ground and well below its eaves."""
    vertices = np.asarray(model.vertices, float)
    xyz, classes = np.asarray(context.xyz, float), np.asarray(context.classes)
    low, top = float(vertices[:, 2].min()), float(np.percentile(vertices[:, 2], 90))
    (x0, y0), (x1, y1) = vertices[:, :2].min(axis=0) - 2.0, vertices[:, :2].max(axis=0) + 2.0
    near = np.flatnonzero((xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1)
                          & (xyz[:, 2] > low + 1.0) & (xyz[:, 2] < low + max(2.0, 0.6 * (top - low))))
    wall = np.isin(classes[near], (BUILDING, WINDOW))
    if context.normals is not None:
        wall |= (np.abs(np.asarray(context.normals)[near, 2]) < 0.3) & (classes[near] != GROUND)
    return xyz[near[wall], :2]


def roof_p90(model, dsm: np.ndarray, hidden=None) -> float | None:
    """90th percentile of the vertical distance to the measured roof, without what lies below a neighbour's roof."""
    from samcloud.buildings.canopies import roof_footprint
    from samcloud.buildings.roof_choice import _roof_faces, roof_heights

    outline = roof_footprint(model.vertices, model.faces, model.face_roles)
    if hidden is not None and not hidden.is_empty:
        outline = outline.difference(hidden.buffer(0.3))
    points = dsm[shapely.contains_xy(outline, dsm[:, 0], dsm[:, 1]) & (dsm[:, 2] > np.asarray(model.vertices)[:, 2].min() + 1.5)] if len(dsm) else dsm
    height = roof_heights(_roof_faces(model), points[:, :2]) if len(points) else np.empty(0)
    distance = np.abs(points[:, 2] - height)[np.isfinite(height)] if len(points) else height
    return float(np.percentile(distance, 90)) if len(distance) >= 20 else None


def _openings(before, model, points: PointSet, context: PointSet, sampler, cfg: dict, border=None) -> tuple[list[dict], int]:
    """The measured windows and doors of the model ``before`` (those on a neighbour's wall are the neighbour's) and how many
    of them no wall of ``model`` can carry."""
    from samcloud.buildings.reconstruct import _openings_of_first

    def own(record: dict) -> bool:
        return border is None or border.is_empty or border.distance(Point(record["middle"][:2])) > 0.5

    records, lost = _openings_of_first(before, model, points, {"dtm_sampler": sampler, "context_points": context}, cfg)
    return [record for record in records if own(record)], sum(map(own, lost))


def build_settled(build: Callable, item, original, cfg: dict, strips: list[dict], seam, *, points: PointSet, context: PointSet,
                  sampler, dsm: np.ndarray, freed: bool = False):
    """The model of ``item``; ``build(instance, config, seam, before=False)`` reconstructs one (``before``: beside
    the instances as they were).  ``original``: the same building before the separation (the same object when nothing moved);
    ``freed``: a lower neighbour does not limit its outline any more."""
    config = with_overhang(cfg, strips, item.building_id, item.footprint)
    model = build(item, config, seam)
    if original is None or (original is item and seam is None and not freed):
        return model
    before = build(original, cfg, None, before=True)
    if model.status == "failed":
        return model if before.status == "failed" else _annex(build, item, config, seam, model, points, sampler)
    if before.status != "ok":
        return model
    touched = any(item.building_id in (row.get("strip_of"), row.get("roof_of")) for row in strips if row.get("moved"))
    try:
        return _choose(build, item, config, seam, model, before, cfg, touched, points, context, sampler, dsm)
    except Exception as exc:  # noqa: BLE001 - the separated model stays
        model.heights["wall_choice"] = {"chosen": "separated", "reason": f"choice failed: {type(exc).__name__}: {exc}"}
        logger.warning("building %s: walls not compared: %s", item.building_id, exc)
        return model


def _choose(build, item, config, seam, model, before, cfg, touched: bool, points, context, sampler, dsm):
    walls, roof = (seam.walls, seam.roof) if seam is not None else (None, None)
    old = ground_footprint(before)
    if walls is not None:
        old = largest_part(old.difference(walls))
    facade = facade_points(context, before)
    records: dict[int, list[dict]] = {}

    def judge(candidate, ground=None) -> dict:
        if candidate is not before:
            records[id(candidate)], lost = _openings(before, candidate, points, context, sampler, cfg, walls)
        fit = wall_fit(ground if ground is not None else ground_footprint(candidate), facade, walls)
        return {"on_facade": fit and round(fit[0], 3), "off_facade": fit and round(fit[1], 3), "roof_p90_m": roof_p90(candidate, dsm, roof),
                "openings_lost": 0 if candidate is before else lost}

    reference = judge(before, old)
    found = {"separated": (model, judge(model))} if model.status == "ok" else {}
    chosen = "separated"
    if not found or not _as_good(found[chosen][1], reference):
        settings = config["buildings"]
        fixed = build(item, {**config, "buildings": {**settings, "separation": {**dict(settings.get("separation") or {}), "walls": old}}}, seam)
        if fixed.status == "ok":
            found["walls_before"] = (fixed, judge(fixed))
        # as before altogether only where no roof changed hands (it would be drawn twice or missing) and nothing overlaps
        if not touched and not any(_shared(before, other) for other in (seam.models if seam is not None else ())):
            found["before"] = (before, reference)
        if not found:
            return model
        good = [name for name in found if _as_good(found[name][1], reference)]
        chosen = good[0] if good else min(found, key=lambda name: _loss(found[name][1], reference))
    result = found[chosen][0]
    if records.get(id(result)):  # a window measured before is placed on the new wall where the search there misses it
        result.heights["first_openings"] = list(result.heights.get("first_openings") or []) + records[id(result)]
    result.heights["wall_choice"] = {"chosen": chosen, "reference": reference, **{name: rating for name, (_m, rating) in found.items() if name != "before"}}
    logger.info("building %s walls: %s", item.building_id, result.heights["wall_choice"])
    return result


def _loss(rating: dict, reference: dict) -> float:
    """How much worse than before, in clear steps of the single measures."""
    loss = float(rating["openings_lost"])
    if rating["on_facade"] is not None and reference["on_facade"] is not None:
        loss += max(0.0, reference["on_facade"] - rating["on_facade"]) / MAX_FIT_LOSS + max(0.0, rating["off_facade"] - reference["off_facade"]) / MAX_FIT_LOSS
    if rating["roof_p90_m"] is not None and reference["roof_p90_m"] is not None:
        loss += max(0.0, rating["roof_p90_m"] - reference["roof_p90_m"]) / _roof_room(reference)
    return loss


def _roof_room(reference: dict) -> float:
    return max(MAX_ROOF_LOSS_M, MAX_ROOF_LOSS_SHARE * reference["roof_p90_m"])


def _as_good(rating: dict, reference: dict) -> bool:
    if rating["openings_lost"]:
        return False
    if rating["on_facade"] is not None and reference["on_facade"] is not None and (
            rating["on_facade"] < reference["on_facade"] - MAX_FIT_LOSS or rating["off_facade"] > reference["off_facade"] + MAX_FIT_LOSS):
        return False
    return rating["roof_p90_m"] is None or reference["roof_p90_m"] is None or rating["roof_p90_m"] <= reference["roof_p90_m"] + _roof_room(reference)


def _shared(first, second) -> bool:
    """Two bodies take the same ground or roof area."""
    from samcloud.buildings.canopies import roof_footprint

    roofs = [roof_footprint(model.vertices, model.faces, model.face_roles) for model in (first, second)]
    return ground_footprint(first).intersection(ground_footprint(second)).area > 0.05 or roofs[0].intersection(roofs[1]).area > 0.05


def _annex(build, item, config, seam, failed, points: PointSet, sampler):
    """A building before, too narrow beside the neighbour's overhang now: built down to ``ANNEX_LIMITS``, else a flat box."""
    from samcloud.buildings.extrude import extrude_lod1
    from samcloud.drone.contracts import BuildingModel

    settings = config["buildings"]
    limits = {**dict(settings.get("plausibility") or {}), **ANNEX_LIMITS}
    model = build(item, {**config, "buildings": {**settings, "plausibility": limits}}, seam)
    if model.status != "failed":
        model.heights["wall_choice"] = {"chosen": "annex", "reason": failed.reason}
        return model
    shape = item.footprint
    if seam is not None:
        shape = largest_part(bridged(shape, seam.walls, seam.gap_m).difference(seam.walls))
    shape = Polygon(shape.exterior) if isinstance(shape, Polygon) and not shape.is_empty else Polygon()
    box = np.asarray(shape.minimum_rotated_rectangle.exterior.coords) if shape.area >= limits["min_area_m2"] else np.zeros((4, 2))
    xyz = np.asarray(points.xyz, float)[np.isin(np.asarray(points.classes), (ROOF_FLAT, ROOF_INCLINED))]
    if seam is not None and len(xyz):
        xyz = xyz[~shapely.contains_xy(seam.roof.buffer(0.1), xyz[:, 0], xyz[:, 1])]
    if min(np.linalg.norm(np.diff(box[:3], axis=0), axis=1)) < limits["min_width_m"] or len(xyz) < 20:
        return failed
    ground, roof_z = float(np.asarray(sampler(shape.representative_point().x, shape.representative_point().y)).item()), float(np.median(xyz[:, 2]))
    if roof_z < ground + 1.5:
        return failed
    vertices, faces, roles = extrude_lod1(shape, roof_z, ground)
    return BuildingModel(item.building_id, "1.2", vertices, faces, roles, "lod1_fallback", f"annex kept as a box: {failed.reason}",
                         heights={"ground": ground, "eave": roof_z, "ridge": roof_z, "height": roof_z - ground, "wall_choice": {"chosen": "box"}})
