# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Combined multi-storey IFC of a project: one IfcBuilding with one IfcBuildingStorey per level.

Built when a project has more than one level with a ``plan_model.json``.  A project with exactly one level IFC (one indoor
level or a drone ``site``) gets an unchanged copy of that IFC instead (``export_single_level_building``), so the viewer
always has a building view.  Every level is built with :func:`samcloud.bim.scene_builder.build_scene` (same elements as its own IFC) and
the scenes are merged under the site / building of the lowest level.  The floor slab of every upper level fills the measured
gap between the ceiling of the level below and its own floor (``stack_storey_slabs``); a stair shaft open through several
levels is one opening with the same outline in the slab of every level it crosses above the lowest (``align_void_openings``); the
floor slab of a level gets an opening where a stair of the level below arrives (``slab_openings_at_stairs``).

The levels must share the plan frame (origin, rotation, scale) and the units per metre (within 1 %); otherwise their metric
coordinates do not line up and the combined file is skipped with a reason.

Output: ``products/bim/building/<project>.ifc`` (+ ``building.json`` with counts and the per-storey elevations).
"""

from __future__ import annotations

import json
import logging
import math
import uuid
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import shapely
from shapely import contains_xy
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from samcloud.bim.core.model import CeilingElement, ParamOrigin, Scene, SlabElement, SpaceElement, StairElement, WallElement
from samcloud.bim.core.model.elements import FenceElement, FenceParams
from samcloud.bim.plan_model import BuildingPlan, load_plan_model

BUILDING_DIRECTORY = ("products", "bim", "building")
STAIR_ARRIVAL_TOLERANCE_M = 0.35
SLAB_MIN_THICKNESS_M = 0.05  # a thinner measured gap is no slab (noise, user-set storeys): the assumed default stays
VOID_CELL_M = 0.25  # plan raster of the void evidence; finer than a stair tread or landing
VOID_BAND_M = 0.10  # points this close to a storey floor / the ceiling below count as that surface
VOID_MAX_SURFACE_SHARE = 0.25  # an open void shows floor / ceiling below in at most this share of its cells (flights, landings)
CEILING_CLASS = 101  # LAS code of the ceiling class (config/classes.json)
FLOOR_CLASS = 102


def building_output_dir(project_root: Path | str) -> Path:
    return Path(project_root).joinpath(*BUILDING_DIRECTORY)


def load_level_plan(project_root: Path | str, level_key: str) -> BuildingPlan | None:
    """The level's ``products/dxf/<level>/ortho/plan_model.json``, None when missing, unreadable or of another level."""
    path = Path(project_root).joinpath("products", "dxf", str(level_key), "ortho", "plan_model.json")
    try:
        plan = load_plan_model(path)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):  # also valid JSON of another shape
        return None
    return plan if plan.level_id == level_key else None


def plan_level_keys(project_root: Path | str) -> list[str]:
    """Indoor levels with a ``plan_model.json`` (the outdoor ``site`` is no storey)."""
    paths = sorted(Path(project_root).joinpath("products", "dxf").glob("*/ortho/plan_model.json"))
    return [path.parent.parent.name for path in paths if path.parent.parent.name != "site"]


def level_plan_models(project_root: Path | str) -> list[BuildingPlan]:
    """All readable level plan models of the project (``products/dxf/<level>/ortho/plan_model.json``), lowest level first.
    Plans left over from storeys that were detected again are skipped (:func:`stale_level_reasons`)."""
    keys = plan_level_keys(project_root)
    stale = stale_level_reasons(project_root, keys)
    for key, reason in stale.items():
        logging.getLogger(__name__).warning("Plan of %s skipped in the building model: %s; compute this storey again.", key, reason)
    plans = [plan for key in keys if key not in stale and (plan := load_level_plan(project_root, key)) is not None]
    return sorted(plans, key=lambda plan: float(plan.floor_z) / max(float(plan.units_per_metre), 1e-9))


def stale_level_reasons(project_root: Path | str, level_keys: Iterable[str]) -> dict[str, str]:
    """The ``level_keys`` whose products (plan, DXF, IFC) show no stored storey of the project, each with the reason: left
    over from an earlier storey detection.  The one rule for the building IFC, the viewer overlay and the project share;
    no storey is stale in a project that never had stored storeys.  ``site`` is stale when it belongs to no present run
    (:func:`samcloud.scan_cad.outdoor.site_left_over`), the building never."""
    from samcloud.dxf.jobs import LEVEL_RENUMBERED_M
    from samcloud.dxf.state import load_state

    state = load_state(project_root)
    stored = {str(level.get("id")): level for level in state.levels if isinstance(level, dict)}
    reasons: dict[str, str] = {}
    level_keys = list(level_keys)
    if "site" in level_keys:
        from samcloud.scan_cad.outdoor import site_left_over

        if site_left_over(project_root):
            reasons["site"] = "the present calculation has no surroundings"
    if not stored and state.levels_meta is None:
        return reasons
    for key in level_keys:
        if key in ("site", BUILDING_DIRECTORY[-1]):
            continue
        if key not in stored:
            reasons[key] = "the storey is not stored any more"
            continue
        plan = load_level_plan(project_root, key) if stored[key].get("floor_z") is not None else None
        if plan is None:
            continue
        # stored heights follow the project scale, the plan keeps the scale it was made with: compare unscaled, in metres
        scale = float(plan.frame.get("scale_factor") or 1.0)
        stored_m = float(stored[key]["floor_z"]) / float(state.scale.get("factor") or 1.0) * scale / max(float(plan.units_per_metre), 1e-9)
        if abs(stored_m - _floor_m(plan)) > LEVEL_RENUMBERED_M:
            reasons[key] = f"its floor is at {_floor_m(plan):.2f} m, the stored storey at {stored_m:.2f} m"
    return reasons


def _floor_m(plan: BuildingPlan) -> float:
    return float(plan.floor_z) / max(float(plan.units_per_metre), 1e-9)


def _neighbour_plan(plan: BuildingPlan, plans: list[BuildingPlan], *, below: bool) -> BuildingPlan | None:
    """The next level below / above ``plan`` (floor at least 0.5 m away) in the same plan frame, None when there is none."""
    floor = _floor_m(plan)
    others = [other for other in plans if other is not plan and other.level_id != plan.level_id and _compatible([plan, other]) is None
              and (_floor_m(other) < floor - 0.5 if below else _floor_m(other) > floor + 0.5)]
    if not others:
        return None
    return max(others, key=_floor_m) if below else min(others, key=_floor_m)


def level_stair_openings(scene: Scene, plan: BuildingPlan, plans: list[BuildingPlan]) -> int:
    """Per-level export: the stair openings of the building IFC in this level's scene (in place).

    The level is combined with its neighbours (the level below when a stair arrives from it, the level above when a stair of
    this level reaches it), the flights are connected to the floors (:func:`connect_stairs_to_storeys`) and the openings cut
    (:func:`slab_openings_at_stairs`: the floor where a stair arrives, the ceiling below it); this level's slabs, ceilings,
    stairs and railings are taken back.  Returns the number of cuts in this level.
    """
    from samcloud.bim.scene_builder import build_scene

    lower = _neighbour_plan(plan, plans, below=True) if stairs_arriving_at(plan, plans) else None
    upper = _neighbour_plan(plan, plans, below=False) if plan.stairs else None
    if lower is None and upper is None:
        return 0
    own = set(scene.storeys)
    kinds = (SlabElement, CeilingElement, StairElement, FenceElement)
    combined = combine_level_scenes([scene] + [build_scene(other) for other in (lower, upper) if other is not None])  # this level first: its building
    connect_stairs_to_storeys(combined)
    before = {key: element for key, element in combined.elements.items() if isinstance(element, kinds) and element.storey_id in own}
    slab_openings_at_stairs(combined)
    after = {key: element for key, element in combined.elements.items() if isinstance(element, kinds) and element.storey_id in own}
    for key in [key for key, element in scene.elements.items() if isinstance(element, kinds) and element.storey_id in own]:
        del scene.elements[key]
    for key, element in after.items():
        scene.elements[key] = element
    return sum(1 for key in after if after[key] is not before.get(key))


def stairs_arriving_at(plan: BuildingPlan, plans: list[BuildingPlan]) -> list[dict[str, Any]]:
    """Plan stairs of the next level below ``plan`` (same frame and units) whose top lies at ``plan``'s floor
    (within ``STAIR_ARRIVAL_TOLERANCE_M``): the per-level floor slab keeps its opening over them."""
    floor = _floor_m(plan)
    lower = _neighbour_plan(plan, plans, below=True)
    if lower is None:
        return []
    upm = max(float(lower.units_per_metre), 1e-9)
    arriving = []
    for stair in lower.stairs or []:
        try:
            top = float(stair.get("to_z")) / upm
        except (TypeError, ValueError):
            continue
        if abs(top - floor) <= STAIR_ARRIVAL_TOLERANCE_M + float(stair.get("riser_height_m") or 0.0) * 1.5:  # a flight snaps 1.5 risers
            arriving.append(stair)
    return arriving


def _compatible(plans: list[BuildingPlan]) -> str | None:
    """None when all plans share frame and units; else the reason why they cannot be combined."""
    first = plans[0]
    for plan in plans[1:]:
        if abs(plan.units_per_metre - first.units_per_metre) > 0.01 * first.units_per_metre:
            return f"level {plan.level_id} uses {plan.units_per_metre:.4f} units per metre, level {first.level_id} {first.units_per_metre:.4f}"
        for key in ("origin", "rotation"):
            if not np.allclose(np.asarray(plan.frame.get(key), dtype=float), np.asarray(first.frame.get(key), dtype=float), atol=1e-6):
                return f"level {plan.level_id} has a different plan frame ({key})"
        if not math.isclose(float(plan.frame.get("scale_factor", 1.0)), float(first.frame.get("scale_factor", 1.0)), rel_tol=1e-6):
            return f"level {plan.level_id} has a different frame scale"
    return None


def _stair_footprint(stair: StairElement, ends: float = 0.0, sides: float = 0.0) -> Polygon:
    """Plan rectangle of the stair, optionally grown by ``ends`` before / after the run and by ``sides`` beside it (metres)."""
    params = stair.params
    if params.treads:  # curved: the treads themselves
        whole = unary_union([Polygon(ring).buffer(0.01, join_style=2) for ring in params.treads]).buffer(max(ends, sides), join_style=2)
        return whole if whole.geom_type == "Polygon" else whole.convex_hull
    angle = math.radians(params.direction)
    d = np.asarray((math.cos(angle), math.sin(angle)))
    n = np.asarray((-d[1], d[0]))
    run = sum(max(flight.riser_count - 1, 0) * params.tread_length + flight.landing_length for flight in params.flights)
    start = np.asarray(params.start, dtype=float)
    half = params.width / 2.0 + sides
    first, last = -ends, run + params.tread_length + ends
    return Polygon([tuple(start + d * a + n * b) for a, b in ((first, -half), (last, -half), (last, half), (first, half))])


def _cut_slab(scene: Scene, key: str, slab: SlabElement, hole: Polygon) -> bool:
    """Cut ``hole`` out of the slab (the largest piece stays); False when it does not touch the slab."""
    outline = Polygon(slab.params.outline, [list(ring) for ring in slab.params.openings])
    if not outline.is_valid or not outline.intersects(hole):
        return False
    cut = outline.difference(hole)
    pieces = [cut] if cut.geom_type == "Polygon" else sorted(getattr(cut, "geoms", []), key=lambda piece: -piece.area)
    if not pieces or pieces[0].is_empty:
        return False
    piece = pieces[0]
    exterior = [(float(x), float(y)) for x, y in list(piece.exterior.coords)[:-1]]
    holes = [[(float(x), float(y)) for x, y in list(ring.coords)[:-1]] for ring in piece.interiors]
    scene.elements[key] = slab.model_copy(update={"params": slab.params.model_copy(update={"outline": exterior, "openings": holes})})
    return True


def _cut_ceilings(scene: Scene, storey_id: str, hole: Polygon) -> bool:
    """Cut ``hole`` out of the storey's ceiling coverings; a ceiling is one ring, so a piece around the hole is split into
    hole-free pieces (extra pieces get derived ids). False when no ceiling touches the hole."""
    from shapely.validation import make_valid

    from samcloud.bim.core.model.elements import StairOver
    from samcloud.bim.scene_builder import _polygons, _ring, _without_holes

    cut = False
    for key, ceiling in [(key, item) for key, item in scene.elements.items() if isinstance(item, CeilingElement) and item.storey_id == storey_id]:
        outline = make_valid(Polygon(ceiling.params.outline))
        if not outline.intersects(hole) or outline.intersection(hole).area <= 1e-6:
            continue
        pieces = [piece for part in _polygons(make_valid(outline.difference(hole))) for piece in _without_holes(part) if piece.area >= 0.05]
        del scene.elements[key]  # replaced by its pieces (none when the void covers it)
        for index, piece in enumerate(pieces):
            ring = [(float(x), float(y)) for x, y in list(piece.exterior.coords)[:-1]]
            element_id = key if index == 0 else str(uuid.uuid5(uuid.NAMESPACE_URL, f"{key}/void/{index}"))
            upstands = [StairOver(outline=_ring(part), plane=item.plane) for item in ceiling.params.upstands if (strip := Polygon(item.outline).buffer(0)).distance(piece) < 1e-3
                        for part in _polygons(strip.difference(hole)) if part.area >= 0.005 and part.distance(piece) < 1e-3]
            scene.elements[element_id] = ceiling.model_copy(update={"id": element_id, "params": ceiling.params.model_copy(update={"outline": ring, "upstands": upstands})})
        cut = True
    return cut


def _floor_slab(element: object) -> bool:
    """A storey floor slab (stair landings are slabs too, but belong to the stair)."""
    return isinstance(element, SlabElement) and element.predefined_type != "LANDING"


def _storey_slabs(scene: Scene, storey_id: str) -> list[tuple[str, SlabElement]]:
    return [(key, element) for key, element in scene.elements.items() if _floor_slab(element) and element.storey_id == storey_id]


def stack_storey_slabs(scene: Scene, measured_ceilings: set[str], max_thickness_m: float) -> list[dict[str, Any]]:
    """Let every upper storey sit flush on the storey below: its floor slab fills the gap between the ceiling layer below
    and its own floor (top = floor elevation, bottom = top of the highest ceiling of the storey below, or the storey
    ceiling without ceiling elements). The gap is measured (floor and ceiling surfaces of the cloud or set by the user)
    when the lower storey's ceiling is known (``measured_ceilings``: storey ids) and the slab is
    ``SLAB_MIN_THICKNESS_M`` .. ``max_thickness_m`` thick; otherwise the assumed thickness stays and the residual gap
    (positive) or overlap (negative) is reported."""
    storeys = sorted(scene.storeys.values(), key=lambda storey: storey.elevation)
    report: list[dict[str, Any]] = []
    for lower, upper in zip(storeys, storeys[1:]):
        layers = [(float(element.params.elevation), float(element.params.thickness)) for element in scene.elements.values()
                  if isinstance(element, CeilingElement) and element.storey_id == lower.id and element.params.rises_to is None
                  and not element.evidence.get("terrace") and not (element.evidence.get("steps") and element.params.elevation > upper.elevation)]  # a hall reaches past the floor above
        underside, layer = max(layers, default=(lower.elevation + (lower.height or 0.0), 0.0))
        gap = upper.elevation - underside
        thickness = gap - layer
        measured = lower.id in measured_ceilings and SLAB_MIN_THICKNESS_M <= thickness and gap <= max_thickness_m
        slabs = _storey_slabs(scene, upper.id)
        for key, slab in slabs:
            if measured:
                scene.elements[key] = slab.model_copy(update={
                    "params": slab.params.model_copy(update={"thickness": thickness}),
                    "param_origin": {**slab.param_origin, "thickness": ParamOrigin.MEASURED},
                })
        used = thickness if measured else (float(slabs[0][1].params.thickness) if slabs else None)
        report.append({
            "storey": upper.name, "measured_gap_m": round(gap, 4), "ceiling_layer_m": round(layer, 4),
            "slab_thickness_m": None if used is None else round(used, 4), "origin": "MEASURED" if measured else "ASSUMED",
            "residual_gap_m": None if used is None else round(upper.elevation - used - (underside + layer), 4),
        })
    return report


EDGE_CLOSURE_M = 0.20  # width of the strip that closes the storey between a lower ceiling and the slab above it


def close_storey_edges(scene: Scene) -> int:
    """Close the slot between the ceilings of a storey and the floor slab above along the outline of the storey and its shafts: a
    suspended ceiling or a slab of unknown thickness leaves the space above the ceiling open to the outside.  The edge of the ceiling
    itself reaches up to the slab (``upstands``).  Returns the number of ceilings changed."""
    from shapely.ops import unary_union

    from samcloud.bim.core.model.elements import StairOver

    from samcloud.bim.scene_builder import _polygons, _ring, _without_holes

    storeys, added = sorted(scene.storeys.values(), key=lambda storey: storey.elevation), 0
    for lower, upper in zip(storeys, storeys[1:]):
        slabs = [(Polygon(slab.params.outline, slab.params.openings).buffer(0), slab.params.top_elevation - slab.params.thickness) for _, slab in _storey_slabs(scene, upper.id)]
        flat = [(key, item, Polygon(item.params.outline).buffer(0)) for key, item in scene.elements.items()
                if isinstance(item, CeilingElement) and item.storey_id == lower.id and item.params.rises_to is None and item.params.plane_normal is None]
        if not slabs or not flat:
            continue
        storey = unary_union([outline.buffer(0.01, join_style=2) for *_, outline in flat]).buffer(-0.01, join_style=2)
        edge = storey.difference(storey.buffer(-EDGE_CLOSURE_M, join_style=2))
        for key, ceiling, outline in flat:
            top = float(ceiling.params.elevation + ceiling.params.thickness)
            strips = [StairOver(outline=_ring(piece), plane=(0.0, 0.0, underside)) for slab, underside in slabs if underside - top >= 0.02
                      for part in _polygons(outline.intersection(edge).intersection(slab)) if part.area > 0.01 for piece in _without_holes(part)]
            if strips:
                added += 1
                scene.elements[key] = ceiling.model_copy(update={"params": ceiling.params.model_copy(update={"upstands": [*ceiling.params.upstands, *strips]})})
    return added


FLAT_ROOF_STEP_M = 1.0  # ceilings of one roof differ by suspended panels, beams and ducts; more is a roof of its own


def level_flat_roofs(scene: Scene) -> int:
    """Give the level ceilings under one flat roof one common top: what hangs below it shapes the underside only.

    Only ceilings with no floor slab above them; pieces that touch and differ by less than ``FLAT_ROOF_STEP_M`` lie under one roof.
    Returns the number of ceilings changed."""
    from shapely.ops import unary_union
    from shapely.strtree import STRtree

    storeys, changed = sorted(scene.storeys.values(), key=lambda storey: storey.elevation), 0
    for number, storey in enumerate(storeys):
        above = unary_union([Polygon(slab.params.outline, slab.params.openings).buffer(0) for upper in storeys[number + 1:] for _, slab in _storey_slabs(scene, upper.id)])
        pieces = [(key, item, outline) for key, item in scene.elements.items()
                  if isinstance(item, CeilingElement) and item.storey_id == storey.id and item.params.rises_to is None and item.params.plane_normal is None
                  and (outline := Polygon(item.params.outline).buffer(0)).area > 0 and outline.intersection(above).area < 0.5 * outline.area]
        if len(pieces) < 2:
            continue
        tree, tops = STRtree([outline for *_, outline in pieces]), [float(item.params.elevation + item.params.thickness) for _, item, _ in pieces]
        left = set(range(len(pieces)))
        while left:
            group = [max(left, key=lambda index: tops[index])]
            left -= set(group)
            for index in group:  # grows while it is read
                for other in tree.query(pieces[index][2], predicate="dwithin", distance=0.05).tolist():
                    if other in left and tops[group[0]] - tops[other] < FLAT_ROOF_STEP_M:
                        group.append(other)
                        left.discard(other)
            for index in group:
                key, item, _outline = pieces[index]
                strips = [strip for strip in item.params.upstands if strip.plane[0] or strip.plane[1] or strip.plane[2] > tops[group[0]] + 1e-3]
                if tops[group[0]] - tops[index] > 1e-3:
                    changed += 1
                    scene.elements[key] = item.model_copy(update={"params": item.params.model_copy(update={"thickness": tops[group[0]] - float(item.params.elevation), "upstands": strips})})
    return changed


def _surface_share(void: Polygon, cells: np.ndarray, xyz: np.ndarray, hit: np.ndarray) -> float:
    """Share of the void cells (``cells``: integer cell indices) that hold a point of ``hit``."""
    inside = hit & contains_xy(void, xyz[:, 0], xyz[:, 1])
    if not inside.any():
        return 0.0
    seen = np.unique(np.floor(xyz[inside, :2] / VOID_CELL_M).astype(np.int64), axis=0)
    return float(len({tuple(cell) for cell in seen} & {tuple(cell) for cell in cells}) / max(len(cells), 1))


def align_void_openings(scene: Scene, xyz: np.ndarray, classes: np.ndarray, floor_classes: tuple[int, ...], *, scanned: bool = False) -> list[dict[str, Any]]:
    """One aligned opening per void that crosses several storeys: the open shaft around the stairs.

    Candidates are the slab openings of all storeys and the pockets over stairs that ``build_scene`` recorded in
    ``scene.derived["samcloud_stair_pockets"]`` (rooms enclose the void on at least one storey, often the lowest, whose
    slab is closed); overlapping ones form one void outline. Both exist only over stairs: an opening without a stair is no
    candidate. The void is open on a storey when the cloud shows neither its floor (``floor_classes`` at the storey elevation) nor the ceiling of the storey below in more than ``VOID_MAX_SURFACE_SHARE`` of the void cells. A void open
    on at least two consecutive storeys is cut with the same outline from the slab of each of them (a storey whose rooms
    cover the void got a filled slab before) except the lowest, where the void ends, and from the ceilings of every crossed
    storey below the top one, so the void is open top to bottom. ``xyz`` are cloud points in the plan frame (metres).
    ``scanned``: a void is no void on a storey that does not reach there (the roof beside a small top storey)."""
    storeys = sorted(scene.storeys.values(), key=lambda storey: storey.elevation)
    if len(storeys) < 2 or len(xyz) == 0:
        return []
    rings = [Polygon(ring) for element in scene.elements.values() if _floor_slab(element) for ring in element.params.openings]
    rings += [Polygon(ring) for ring in scene.derived.get("samcloud_stair_pockets") or []]
    merged = unary_union([ring.buffer(0) for ring in rings if len(ring.exterior.coords) >= 4]) if rings else Polygon()
    voids = [merged] if merged.geom_type == "Polygon" else list(getattr(merged, "geoms", []))
    floor = np.isin(classes, floor_classes)
    ceiling = classes == CEILING_CLASS
    report: list[dict[str, Any]] = []
    for void in voids:
        if void.is_empty:
            continue
        x0, y0, x1, y1 = void.bounds
        gx, gy = np.meshgrid(np.arange(x0 + VOID_CELL_M / 2, x1, VOID_CELL_M), np.arange(y0 + VOID_CELL_M / 2, y1, VOID_CELL_M))
        centres = np.column_stack([gx.ravel(), gy.ravel()])
        centres = centres[contains_xy(void, centres[:, 0], centres[:, 1])]
        if len(centres) == 0:
            continue
        cells = np.floor(centres / VOID_CELL_M).astype(np.int64)
        open_on = []
        for index, storey in enumerate(storeys):
            floor_share = _surface_share(void, cells, xyz, floor & (np.abs(xyz[:, 2] - storey.elevation) <= VOID_BAND_M))
            below = storeys[index - 1] if index else None
            ceiling_share = 0.0 if below is None or below.height is None else _surface_share(
                void, cells, xyz, ceiling & (np.abs(xyz[:, 2] - (below.elevation + below.height)) <= VOID_BAND_M))
            reached = not scanned or any(Polygon(slab.params.outline).convex_hull.intersection(void).area >= 0.5 * void.area for _, slab in _storey_slabs(scene, storey.id))
            open_on.append(reached and floor_share <= VOID_MAX_SURFACE_SHARE and ceiling_share <= VOID_MAX_SURFACE_SHARE)
        crossed = [storey for index, storey in enumerate(storeys) if open_on[index]
                   and ((index > 0 and open_on[index - 1]) or (index + 1 < len(storeys) and open_on[index + 1]))]
        if not crossed:
            continue
        cut_on = [storey.name for storey in crossed if storey is not storeys[0]
                  and any([_cut_slab(scene, key, slab, void) for key, slab in _storey_slabs(scene, storey.id)])]
        # the ceiling of a crossed storey is open where the void goes on above it (the top storey keeps its roof)
        ids = {storey.id for storey in crossed}
        ceilings_cut = [lower.name for lower, upper in zip(storeys, storeys[1:])
                        if lower.id in ids and upper.id in ids and _cut_ceilings(scene, lower.id, void)]
        railings = [railing for lower, upper in zip(storeys, storeys[1:]) if lower.id in ids and upper.id in ids
                    for railing in _void_railings(scene, void, upper, xyz, classes)]
        for railing in railings:
            scene.add(railing)
        report.append({"area_m2": round(void.area, 3), "bounds": [round(value, 3) for value in void.bounds],
                       "storeys": [storey.name for storey in crossed], "cut_storeys": cut_on, "cut_ceilings": ceilings_cut,
                       "railings": [{"storey": scene.storeys[r.storey_id].name, "length_m": round(LineString([p[:2] for p in r.params.axis]).length, 3),
                                     "height_m": r.params.height, "origin": r.param_origin["height"].value} for r in railings]})
    return report


RAILING_CLASS = 107  # LAS code of the railing class (config/classes.json)
RAILING_DEFAULT_HEIGHT_M = 1.0  # assumed guard height when no railing points are seen
RAILING_MIN_LENGTH_M = 0.3  # shorter free void edges are corners between blockers, no railing
RAILING_CLEAR_M = 0.20  # a void edge this close to a wall or to the end of a stair flight needs no railing (the stair continues there)
RAILING_FLIGHT_SIDE_M = 0.10  # beside a flight only the edge along the flight itself; farther away there is floor and a drop behind it


def _void_railings(scene: Scene, void: Polygon, storey: Any, xyz: np.ndarray, classes: np.ndarray) -> list[FenceElement]:
    """Guard railings along the free edges of a void at the floor of ``storey`` (the void drops to the storey below): the
    void outline minus walls of the storey and stair flights / landings that start or arrive at this floor.  Height from
    railing points along the edge, else ``RAILING_DEFAULT_HEIGHT_M`` (ASSUMED)."""
    from samcloud.bim.core.geometry.stairs import compute_stair_geometry

    elevation = storey.elevation
    blockers = []
    for element in scene.elements.values():
        if isinstance(element, WallElement) and element.storey_id == storey.id:
            blockers.append(LineString([element.params.start, element.params.end]).buffer(element.params.thickness / 2 + RAILING_CLEAR_M))
        elif isinstance(element, StairElement):
            own = scene.storeys.get(element.storey_id or "")
            if own is None:
                continue
            geometry = compute_stair_geometry(element, own.elevation)
            if min(abs(geometry.base_z - elevation), abs(geometry.top_z - elevation)) <= STAIR_ARRIVAL_TOLERANCE_M:
                blockers.append(_stair_footprint(element, ends=RAILING_CLEAR_M, sides=RAILING_FLIGHT_SIDE_M))
        elif isinstance(element, SlabElement) and element.predefined_type == "LANDING" and abs(element.params.top_elevation - elevation) <= STAIR_ARRIVAL_TOLERANCE_M:
            blockers.append(Polygon(element.params.outline).buffer(RAILING_CLEAR_M, join_style=2))
    ring = LineString(void.exterior.coords)
    edge = ring.difference(unary_union(blockers)) if blockers else ring
    pieces = [edge] if edge.geom_type == "LineString" else list(getattr(edge, "geoms", []))
    if len(pieces) > 1:  # the ring start is no real end: join the pieces meeting there
        from shapely.ops import linemerge

        merged = linemerge(pieces)
        pieces = [merged] if merged.geom_type == "LineString" else list(merged.geoms)
    railings = []
    for index, piece in enumerate(piece for piece in pieces if piece.geom_type == "LineString" and piece.length >= RAILING_MIN_LENGTH_M):
        near = (classes == RAILING_CLASS) & (xyz[:, 2] > elevation + 0.2) & (xyz[:, 2] < elevation + 1.5)
        if near.any():
            near[near] = shapely.distance(piece, shapely.points(xyz[near, :2])) <= 0.3
        measured = int(near.sum()) >= 10
        height = float(np.clip(np.percentile(xyz[near, 2], 95) - elevation, 0.6, 1.3)) if measured else RAILING_DEFAULT_HEIGHT_M
        key = f"{storey.id}/void/{round(void.centroid.x, 2)}/{round(void.centroid.y, 2)}/{index}"
        railings.append(FenceElement(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, key)), name="Railing void edge", storey_id=storey.id, predefined_type="GUARDRAIL",
            params=FenceParams(axis=[(float(x), float(y), elevation + height) for x, y in piece.coords], height=height, thickness=0.05),
            param_origin={"height": ParamOrigin.MEASURED if measured else ParamOrigin.ASSUMED, "axis": ParamOrigin.FITTED},
            evidence={"void_edge": True, "height_measured": measured},
        ))
    return railings


UNSEEN_RISERS = 3  # the first steps of a flight are often hidden or turn: up to here a foot in the air is a wrong reading
STEP_M, MIN_TREAD_M = 0.63, 0.15  # twice the riser and the tread together make one step of a person


def _foot_on_the_floor(scene: Scene, stair: StairElement, floor: float, flight: tuple[float, float, int, float]) -> tuple[tuple[float, float, int, float], float, float]:
    """``(flight, run added in front of it, tread)``: a flight whose foot hangs above the ``floor`` of its storey is led down to it unless
    something carries it (another flight, a raised room).  The missing steps lie within its run or in front of it, where no wall
    stands, whichever is the better stair to walk on."""
    from samcloud.bim.structure_scene import FLIGHT_SNAP_RISERS

    base, top, count, riser = flight
    params = stair.params
    unchanged = flight, 0.0, params.tread_length
    added = int(round((base - floor) / riser))
    if not FLIGHT_SNAP_RISERS * riser < base - floor or added > UNSEEN_RISERS:
        return unchanged
    along = np.array([math.cos(math.radians(params.direction)), math.sin(math.radians(params.direction))])
    foot = np.asarray(params.start, dtype=float)
    near = shapely.Point(foot).buffer(0.5)
    for element in scene.elements.values():
        if isinstance(element, StairElement) and element is not stair and element.storey_id in scene.storeys:
            other = scene.storeys[element.storey_id].elevation + element.params.base_offset + element.params.step_count * element.params.riser_height
            if abs(other - base) <= FLIGHT_SNAP_RISERS * riser:
                return unchanged
        elif isinstance(element, SpaceElement) and element.storey_id == stair.storey_id and "MeasuredFloorOffset" in element.properties:
            raised = abs(floor + float(element.properties["MeasuredFloorOffset"].value) - base) <= FLIGHT_SNAP_RISERS * riser
            if raised and element.params.outline and Polygon(element.params.outline).intersects(near):
                return unchanged
    steps = LineString([foot, foot - along * added * params.tread_length]).buffer(params.width / 2.0, cap_style=2)
    walls = [LineString([wall.params.start, wall.params.end]).buffer(wall.params.thickness / 2.0, cap_style=2)
             for wall in scene.elements.values() if isinstance(wall, WallElement) and wall.storey_id == stair.storey_id]
    lowered = floor, top, count + added, (top - floor) / (count + added)
    within = lowered, 0.0, params.tread_length * (count - 1) / (count + added - 1)
    choices = [within] if within[2] >= MIN_TREAD_M else []
    if steps.intersection(unary_union(walls)).area <= 0.1 * steps.area:
        choices.append((lowered, added * params.tread_length, params.tread_length))
    return min(choices, key=lambda choice: abs(2 * lowered[3] + choice[2] - STEP_M), default=unchanged)


def connect_stairs_to_storeys(scene: Scene) -> int:
    """Stair flights of the combined building meet the floors and landings they start / arrive at
    (:func:`samcloud.bim.structure_scene.snap_flight`); their railings follow.  Returns the flights changed."""
    from samcloud.bim.core.model.elements import StairFlight
    from samcloud.bim.structure_scene import flight_railing, snap_flight

    levels = [storey.elevation for storey in scene.storeys.values()]
    levels += [element.params.top_elevation for element in scene.elements.values() if isinstance(element, SlabElement) and element.predefined_type == "LANDING"]
    changed = 0
    for key, stair in list(scene.elements.items()):
        own = scene.storeys.get(stair.storey_id or "") if isinstance(stair, StairElement) else None
        if own is None:
            continue
        params = stair.params
        base = own.elevation + params.base_offset
        new = snap_flight(base, base + params.step_count * params.riser_height, params.step_count, params.riser_height, levels)
        back, tread = 0.0, params.tread_length
        if not params.treads and not any(abs(level - new[0]) < 1e-6 for level in levels):  # drawn treads keep their place
            new, back, tread = _foot_on_the_floor(scene, stair, own.elevation, new)
        if abs(new[0] - base) < 1e-6 and new[2] == params.step_count and abs(new[3] - params.riser_height) < 1e-9:
            continue
        for railing_key, railing in list(scene.elements.items()):  # along their own axis: they rise with the flight
            if isinstance(railing, FenceElement) and railing.evidence.get("stair_id") == key and (params.treads or railing.evidence.get("own_axis")):
                height, grown = float(railing.evidence.get("own_axis") or railing.params.height), (new[1] - new[0]) / (params.step_count * params.riser_height)
                axis = [(x, y, new[0] + (z - height - base) * grown + height) for x, y, z in railing.params.axis]
                scene.elements[railing_key] = railing.model_copy(update={"params": railing.params.model_copy(update={"axis": axis})})
        if params.treads:  # as many risers as treads were drawn: only their height adapts
            riser = (new[1] - new[0]) / params.step_count
            scene.elements[key] = stair.model_copy(update={"params": params.model_copy(update={"base_offset": new[0] - own.elevation, "riser_height": riser})})
            changed += 1
            continue
        start = (params.start[0] - back * math.cos(math.radians(params.direction)), params.start[1] - back * math.sin(math.radians(params.direction)))
        params = params.model_copy(update={"start": start, "tread_length": tread, "base_offset": new[0] - own.elevation, "step_count": new[2], "riser_height": new[3],
                                           "flights": [StairFlight(riser_count=new[2])]})
        scene.elements[key] = stair.model_copy(update={"params": params})
        changed += 1
        for railing_key, railing in list(scene.elements.items()):
            if isinstance(railing, FenceElement) and railing.evidence.get("stair_id") == key and not railing.evidence.get("own_axis"):
                scene.elements[railing_key] = flight_railing(
                    railing_key, params, own.elevation, str(railing.evidence.get("side")), float(railing.params.height),
                    bool(railing.evidence.get("height_measured")), railing.storey_id or own.id, railing.building_id, key)
    return changed




def merge_storey_windows(scene: Scene) -> list[dict[str, Any]]:
    """One window for a window band through several storeys (stairwell window): vertically aligned windows on parallel
    host walls of consecutive storeys (see ``openings3d.storeywindows.window_continues``), the lower one reaching
    its wall top and the upper one starting at its floor, become the lowest window, its opening raised to the top of the
    highest.  The upper pieces keep their openings as voids in their own walls; the floor slabs between get the window
    cut out at the facade.  Returns one record per merged window."""
    from samcloud.bim.core.model.elements import OpeningElement, WindowElement
    from samcloud.bim.openings3d.storeywindows import window_continues

    pieces = []
    for window in scene.elements.values():
        opening = scene.elements.get(window.params.opening_id) if isinstance(window, WindowElement) else None
        wall = scene.elements.get(opening.params.host_wall_id) if isinstance(opening, OpeningElement) else None
        storey = scene.storeys.get(wall.storey_id or "") if isinstance(wall, WallElement) else None
        if storey is None:
            continue
        start, end = np.asarray(wall.params.start, float), np.asarray(wall.params.end, float)
        length = float(np.hypot(*(end - start)))
        if length <= 0:
            continue
        direction = (end - start) / length
        base = storey.elevation + float(wall.params.base_offset)
        z0 = base + float(opening.params.sill_height)
        pieces.append({"window": window, "opening": opening, "wall": wall, "storey": storey, "direction": direction,
                       "centre": start + direction * float(opening.params.position_along_axis), "width": float(opening.params.width),
                       "z0": z0, "z1": z0 + float(opening.params.height),
                       "thickness": float(wall.params.thickness), "floor": storey.elevation, "wall_top": base + float(wall.params.height)})
    pieces.sort(key=lambda piece: piece["z0"])
    above: dict[int, int] = {}
    for i, low in enumerate(pieces):
        for j, high in enumerate(pieces):
            if high["storey"].elevation <= low["storey"].elevation or j in above.values():
                continue
            if window_continues(low, high):
                above[i] = j
                break
    merged = []
    heads = [i for i in above if i not in above.values()]
    for head in heads:
        chain = [head]
        while chain[-1] in above:
            chain.append(above[chain[-1]])
        low, top = pieces[chain[0]], pieces[chain[-1]]
        opening = low["opening"]
        scene.elements[opening.id] = opening.model_copy(update={
            "params": opening.params.model_copy(update={"height": top["z1"] - low["z0"]}),
            "evidence": {**opening.evidence, "spans_storeys": [pieces[i]["storey"].name for i in chain]},
        })
        for index in chain[1:]:
            piece = pieces[index]
            del scene.elements[piece["window"].id]  # its opening stays: the void in the upper wall
            normal = np.asarray((-low["direction"][1], low["direction"][0]))
            half_w, half_t = low["width"] / 2.0, float(low["wall"].params.thickness) / 2.0 + 0.05
            footprint = Polygon([tuple(low["centre"] + low["direction"] * a + normal * b) for a, b in
                                 ((-half_w, -half_t), (half_w, -half_t), (half_w, half_t), (-half_w, half_t))])
            for key, slab in _storey_slabs(scene, piece["storey"].id):
                _cut_slab(scene, key, slab, footprint)
        merged.append({"window": low["window"].name or low["window"].id, "storeys": [pieces[i]["storey"].name for i in chain],
                       "bottom_m": round(low["z0"], 3), "top_m": round(top["z1"], 3)})
    return merged


def _analysis_cloud(project_root: Path | str) -> tuple[np.ndarray, np.ndarray] | None:
    """Aligned preview points of the DXF stage (the frame the storeys were detected in) and their classes, or None."""
    from zipfile import BadZipFile

    from samcloud.dxf.jobs import _read_analysis_preview
    from samcloud.dxf.state import load_state

    path = Path(project_root).joinpath("products", "dxf", "preview.npz")
    if not path.is_file():
        return None
    try:
        state = load_state(project_root)
        xyz, classes = _read_analysis_preview(path, float(state.scale.get("factor", 1.0)), logging.getLogger(__name__))
        if state.alignment and "rotation" in state.alignment:
            xyz = np.asarray(xyz, dtype=np.float64) @ np.asarray(state.alignment["rotation"], dtype=np.float64).T
    except (OSError, ValueError, KeyError, RuntimeError, BadZipFile):
        return None
    return np.asarray(xyz, dtype=np.float64), np.asarray(classes)


def _stair_shaft(scene: Scene, stair: StairElement, elevation: float) -> Polygon:
    """Footprint of the stair; of a scanned stair (evidence ``shaft``) with its landing and the flights below that arrive there."""
    footprint = _stair_footprint(stair)
    if not stair.evidence.get("shaft"):
        return footprint
    base = elevation + stair.params.base_offset
    parts = [footprint]
    for landing in scene.elements.values():
        if isinstance(landing, SlabElement) and landing.predefined_type == "LANDING" and landing.storey_id == stair.storey_id and (
            abs(landing.params.top_elevation - base) <= stair.params.riser_height) and Polygon(landing.params.outline).distance(footprint) <= 0.3:
            parts.append(Polygon(landing.params.outline).buffer(0.0))
            parts += [_stair_footprint(other) for other in scene.elements.values() if isinstance(other, StairElement) and other is not stair and other.storey_id == stair.storey_id
                      and abs(elevation + other.params.base_offset + other.params.step_count * other.params.riser_height - base) <= stair.params.riser_height
                      and _stair_footprint(other).distance(parts[-1]) <= 0.3]
    from samcloud.scan_cad.stair_parts import stair_shaft

    return stair_shaft(parts)


def _stair_hole_railings(scene: Scene, xyz: np.ndarray, classes: np.ndarray) -> None:
    """The railings at the edge of the openings over measured stairs, on the floor the stair arrives at; only where points show them."""
    from samcloud.ortho.vector.structure.common import LevelPoints
    from samcloud.scan_cad.stair_parts import rails_along

    seen = np.isin(classes, (RAILING_CLASS,))
    points = LevelPoints(np.asarray(xyz[seen], dtype=float), np.asarray(classes[seen]), 0.0)
    for key, stair in list(scene.elements.items()):
        own = scene.storeys.get(stair.storey_id or "") if isinstance(stair, StairElement) and stair.evidence.get("shaft") else None
        if own is None:
            continue
        top = own.elevation + stair.params.base_offset + stair.params.step_count * stair.params.riser_height
        upper = next((storey for storey in scene.storeys.values() if storey.elevation > own.elevation + 0.5 and abs(storey.elevation - top) <= STAIR_ARRIVAL_TOLERANCE_M), None)
        if upper is None:
            continue
        # not where the next flight goes on over this one: its railing is there already
        above = [_stair_footprint(other, sides=RAILING_FLIGHT_SIDE_M) for other in scene.elements.values() if isinstance(other, StairElement) and other.storey_id == upper.id]
        edge = LineString(_stair_shaft(scene, stair, own.elevation).exterior.coords).difference(unary_union(above))
        from shapely.ops import linemerge

        edge = linemerge(edge) if edge.geom_type == "MultiLineString" else edge
        for part in getattr(edge, "geoms", [edge]):
            path = np.asarray(part.coords)
            for index, rail in enumerate(rails_along(np.column_stack((path, np.full(len(path), upper.elevation))), points) if len(path) > 1 else []):
                if rail["kind"] != "railing":
                    continue
                scene.add(FenceElement(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{key}/hole/{path[0][0]:.2f}/{path[0][1]:.2f}/{index}")), name="Railing stair opening", storey_id=upper.id,
                    building_id=stair.building_id, predefined_type="GUARDRAIL", params=FenceParams(axis=rail["axis"], height=rail["height_m"], thickness=0.05),
                    param_origin={"height": ParamOrigin.MEASURED, "axis": ParamOrigin.FITTED}, evidence={"void_edge": True, "height_measured": True}))


def slab_openings_at_stairs(scene: Scene, margin_m: float = 0.05) -> int:
    """Cut the floor slab of the storey a stair arrives at (stair top within tolerance of its elevation); returns the cut count."""
    storeys = sorted(scene.storeys.values(), key=lambda storey: storey.elevation)
    cuts = 0
    for element in list(scene.elements.values()):
        if not isinstance(element, StairElement):
            continue
        own = scene.storeys.get(element.storey_id or "")
        if own is None:
            continue
        top = own.elevation + element.params.base_offset + element.params.step_count * element.params.riser_height
        upper = [storey for storey in storeys if storey.elevation > own.elevation + 0.5 and abs(storey.elevation - top) <= STAIR_ARRIVAL_TOLERANCE_M]
        if not upper:
            continue
        hole = _stair_shaft(scene, element, own.elevation).buffer(margin_m, join_style=2)
        for key, slab in _storey_slabs(scene, upper[0].id):
            cuts += _cut_slab(scene, key, slab, hole)
        _cut_ceilings(scene, own.id, hole)  # the flight passes the ceiling of its own storey too (not counted: slab cuts only)
    return cuts


def combine_level_scenes(scenes: list[Scene]) -> Scene:
    """Merge per-level scenes (lowest first) into one scene with the site / building of the first."""
    first = scenes[0]
    site = next(iter(first.sites.values()))
    building = next(iter(first.buildings.values()))
    combined = Scene(settings=first.settings, sites={site.id: site}, buildings={building.id: building})
    for scene in scenes:
        for storey in scene.storeys.values():
            combined.storeys[storey.id] = storey.model_copy(update={"building_id": building.id})
        for element in scene.elements.values():
            update: dict[str, Any] = {}
            if element.building_id is not None:
                update["building_id"] = building.id
            if element.site_id is not None:
                update["site_id"] = site.id
            combined.add(element.model_copy(update=update) if update else element)
        for key, value in scene.types.items():
            combined.types.setdefault(key, value)
    frame = dict(first.derived.get("samcloud_frame") or {})
    frame["LevelId"] = "building"
    frame["LevelName"] = ", ".join(str(storey.name) for storey in sorted(combined.storeys.values(), key=lambda item: item.elevation))
    combined.derived["samcloud_frame"] = frame
    combined.derived["samcloud_stair_pockets"] = [ring for scene in scenes for ring in scene.derived.get("samcloud_stair_pockets") or []]
    return combined


def add_scan_origin(scene: Scene, project_root: Path | str) -> None:
    """Laser scan in a local system: ``SAMcloud_Frame`` leads to the coordinates of the scan file, not of the reduced cloud."""
    from samcloud.pointcloud.georeference import local_scan_origin

    origin, frame = local_scan_origin(project_root), scene.derived.get("samcloud_frame")
    if origin is not None and frame and frame.get("Origin") is not None:
        frame["Origin"] = [float(a) + float(b) for a, b in zip(frame["Origin"], origin)]


def export_building_ifc(project_root: Path | str) -> dict[str, Any] | None:
    """Write the combined IFC (more than one level, or one with the outdoor zone of a scan) or the single-level building copy; None without any level IFC."""
    from samcloud.bim.core.geometry.scene_geometry import compute_scene_geometry
    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.scene_builder import build_scene
    from samcloud.bim.shell_check import shell_report

    plans = level_plan_models(project_root)
    from samcloud.scan_cad.outdoor import has_site

    if not plans or len(plans) == 1 and not has_site(project_root, plans):
        return export_single_level_building(project_root)
    out_dir = building_output_dir(project_root)
    reason = _compatible(plans)
    if reason is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {"written": False, "reason": reason, "levels": [plan.level_id for plan in plans]}
        stored: dict[str, Any] = summary
        existing = building_ifc_path(project_root)
        if existing is not None:  # the earlier building model stays in use: keep what it shows and mark it
            previous = _building_summary(project_root)
            stored = {**previous, "written": False, "reason": reason, "ifc": existing.name, "levels": previous.get("levels") or [], "outdated": reason}
            logging.getLogger(__name__).warning("The building IFC is outdated and could not be renewed: %s.", reason)
        (out_dir / "building.json").write_text(json.dumps(stored, indent=2), encoding="utf-8")
        return summary
    from samcloud.dxf.config import load_dxf_config
    from samcloud.scan_cad.project import is_scan_project

    levels_config = load_dxf_config().levels
    if is_scan_project(project_root):
        from samcloud.scan_cad.walls import end_at_next_floor

        plans = [end_at_next_floor(plan, above) for plan, above in zip(plans, [*plans[1:], None])]
    scenes = [build_scene(plan, arriving_stairs=stairs_arriving_at(plan, plans)) for plan in plans]
    combined = combine_level_scenes(scenes)
    measured = {storey_id for plan, scene in zip(plans, scenes) if plan.ceiling_z is not None and plan.ceiling_z > plan.floor_z
                for storey_id in scene.storeys}
    slabs = stack_storey_slabs(combined, measured, levels_config.max_slab_thickness_m)
    stairs_connected = connect_stairs_to_storeys(combined)
    scanned = is_scan_project(project_root)
    windows_merged = [] if scanned else merge_storey_windows(combined)  # the scan measures the panes of every storey
    cloud = _analysis_cloud(project_root)
    voids = [] if cloud is None else align_void_openings(combined, *cloud, (FLOOR_CLASS, *levels_config.slab_floor_classes), scanned=scanned)
    cuts = slab_openings_at_stairs(combined)
    if scanned and cloud is not None:
        _stair_hole_railings(combined, *cloud)
    edges_closed = close_storey_edges(combined) if scanned else 0
    if scanned:
        level_flat_roofs(combined)
    site_elements: dict[str, int] = {}
    if scanned:
        from samcloud.scan_cad.project import set_map_reference

        set_map_reference(combined, project_root, plans[0].frame)
    if has_site(project_root, plans):
        from samcloud.scan_cad.outdoor import add_site_elements

        site_elements = add_site_elements(combined, project_root, plans)
    path = out_dir / f"{Path(project_root).name}.ifc"
    add_scan_origin(combined, project_root)
    result = write_ifc(combined, path)
    summary = {
        "shell": shell_report(combined, compute_scene_geometry(combined)) if scanned else {},
        "written": True, "ifc": path.name, "levels": [plan.level_id for plan in plans],
        "storeys": [{"name": storey.name, "elevation_m": round(storey.elevation, 4)} for storey in sorted(combined.storeys.values(), key=lambda item: item.elevation)],
        "slabs": slabs, "stairs_connected": stairs_connected, "windows_merged": windows_merged, "void_openings": voids if cloud is not None else "no analysis cloud (products/dxf/preview.npz)",
        "slab_openings_at_stairs": cuts, "storey_edges_closed": edges_closed, "counts": dict(result.counts), "warnings": list(result.warnings)[:50], "incomplete": bool(result.incomplete),
    }
    if site_elements:
        summary["site_elements"] = site_elements
    try:  # viewer assets of the combined file (model.glb + props.json); the IFC stays valid without them
        assets = export_building_viewer(project_root)
        if assets is not None:
            summary["viewer"] = {"glb": assets["glb"], "props": assets["props"], "elements": assets["elements"], "storeys": assets["storeys"]}
    except Exception as error:  # noqa: BLE001
        summary["viewer"] = {"error": str(error)}
    (out_dir / "building.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def level_ifc_files(project_root: Path | str) -> dict[str, Path]:
    """Level key -> IFC of every level folder in ``products/bim`` (indoor levels and ``site``), building excluded."""
    from samcloud.bim import ui_data

    found: dict[str, Path] = {}
    root = Path(project_root).joinpath("products", "bim")
    if not root.is_dir():
        return found
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name == BUILDING_DIRECTORY[-1]:
            continue
        ifc = ui_data.find_ifc(project_root, folder.name)
        if ifc is not None:
            found[folder.name] = ifc
    return found


def export_single_level_building(project_root: Path | str) -> dict[str, Any] | None:
    """Building view of a project with exactly one level IFC (one indoor level or a drone ``site``).

    The level IFC already holds one site / building / storey, so it is copied unchanged to
    ``products/bim/building/<project>.ifc`` and the viewer assets are exported from the copy.  None when the project has
    no level IFC or more than one (the multi-level path builds those); IFCs left over from replaced storeys do not count,
    and an existing building model that shows such a storey is marked outdated (:func:`_mark_building_outdated`).
    """
    import shutil

    levels = level_ifc_files(project_root)
    stale = stale_level_reasons(project_root, levels)
    levels = {key: path for key, path in levels.items() if key not in stale}
    if len(levels) != 1:
        _mark_building_outdated(project_root)
        return None
    (level, source), = levels.items()
    out_dir = building_output_dir(project_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{Path(project_root).name}.ifc"
    temporary = out_dir / f".{path.name}.tmp"
    shutil.copyfile(source, temporary)
    temporary.replace(path)
    summary: dict[str, Any] = {"written": True, "ifc": path.name, "levels": [level], "source": f"{level}/{source.name}", "single_level": True}
    (out_dir / "building.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    try:
        assets = export_building_viewer(project_root)
        if assets is not None:
            summary["viewer"] = {"glb": assets["glb"], "props": assets["props"], "elements": assets["elements"], "storeys": assets["storeys"]}
    except Exception as error:  # noqa: BLE001
        summary["viewer"] = {"error": str(error)}
    (out_dir / "building.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _building_summary(project_root: Path | str) -> dict[str, Any]:
    """``building.json`` of the last building export, {} when missing or unreadable."""
    try:
        data = json.loads((building_output_dir(project_root) / "building.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _mark_building_outdated(project_root: Path | str) -> None:
    """Set ``outdated`` (the reason) in ``building.json`` when the existing building model shows storeys that were replaced
    and cannot be built again yet.  The files stay; the next successful export writes a new summary without the mark."""
    if building_ifc_path(project_root) is None:
        return
    summary = _building_summary(project_root)
    shown = summary.get("levels") or [*plan_level_keys(project_root), *level_ifc_files(project_root)]
    stale = stale_level_reasons(project_root, [str(key) for key in shown])
    if not stale:
        return
    reason = "; ".join(f"{key}: {text}" for key, text in stale.items())
    logging.getLogger(__name__).warning("The building IFC is outdated (%s). Compute the storeys again to renew it.", reason)
    summary["outdated"] = reason
    (building_output_dir(project_root) / "building.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def building_ifc_path(project_root: Path | str) -> Path | None:
    """The combined IFC: ``building.json``'s ``ifc`` when present, else the newest ``*.ifc`` in the building folder."""
    out_dir = building_output_dir(project_root)
    if not out_dir.is_dir():
        return None
    name = _building_summary(project_root).get("ifc")
    if isinstance(name, str) and name and Path(name).name == name and (out_dir / name).is_file():
        return out_dir / name
    matches = sorted(out_dir.glob("*.ifc"), key=lambda path: (path.stat().st_mtime, path.name))
    return matches[-1] if matches else None


def export_building_viewer(project_root: Path | str) -> dict[str, Any] | None:
    """Write ``model.glb`` + ``props.json`` for the combined IFC (same code path as a level); None without a building IFC."""
    from samcloud.bim import viewer_export

    ifc_path = building_ifc_path(project_root)
    if ifc_path is None:
        return None
    assets = viewer_export.export_viewer_assets(ifc_path, ifc_path.parent)
    props = json.loads(assets.props_path.read_text(encoding="utf-8"))
    elements = props.get("elements") or {}
    storeys = sorted({str(info.get("storey")) for info in elements.values() if isinstance(info, dict) and info.get("storey")})
    return {"ifc": ifc_path.name, "glb": assets.glb_path.name, "props": assets.props_path.name, "elements": len(elements),
            "storeys": storeys, "counts": dict(assets.counts)}


def ensure_building_viewer(project_root: Path | str) -> dict[str, Any]:
    """Building viewer assets for an existing project from its existing products (no pipeline run).

    Uses an existing combined IFC; without one, tries to write it from the level plan models (needs two or more levels).
    Only ``products/bim/building`` is written.
    """
    summary = export_building_ifc(project_root)
    if summary is not None:
        if not summary.get("written"):
            return {"written": False, "reason": summary.get("reason", "building IFC not written")}
        viewer = summary.get("viewer") or {}
        if "glb" in viewer:
            return {"written": True, "ifc": summary["ifc"], "levels": summary.get("levels", []), **viewer}
    outdated = _building_summary(project_root).get("outdated")
    if outdated:
        return {"written": False, "reason": f"the building IFC is outdated ({outdated})"}
    assets = export_building_viewer(project_root)
    if assets is None:
        return {"written": False, "reason": "no combined building IFC"}
    return {"written": True, **assets}


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Write model.glb + props.json of the combined building IFC of a project")
    parser.add_argument("--project", required=True, type=Path)
    args = parser.parse_args(argv)
    result = ensure_building_viewer(args.project)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

