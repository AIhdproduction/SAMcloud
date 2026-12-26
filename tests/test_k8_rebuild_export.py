# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""rebuild_building reaches a commit (replay of a real call sequence with a fake provider), a worse rebuild is refused
with concrete feedback, the export bugs of the drone review (doors above the ground, ambiguous IFC lookups, unstable
GUIDs, missing labels, site elements on roofs) and the consistent building footprints of a merged building.

Synthetic scenes and the synthetic drone project only: no GPU, no LLM, no real project."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).parent))

from samcloud.bim.core.model import (  # noqa: E402
    BuildingElement, BuildingParams, DoorElement, DoorParams, FenceElement, FenceParams, SiteWallElement, SiteWallParams,
    WallElement, WallFunction, WallJustification, WallParams,
)

ORIGIN = (2_600_000.0, 1_200_000.0, 500.0)


# ------------------------------------------------------------------------------------------------------------ helpers

def _prism(ring, top, bottom=0.0, bid="building-1", slope_x: float = 0.0):
    """Closed prism over a CCW ring: ground (0), walls (1), flat roof (2); the bottom may slope along x."""
    ring = [tuple(map(float, p)) for p in ring]
    n = len(ring)
    vertices = [(x, y, bottom + slope_x * x) for x, y in ring] + [(x, y, top) for x, y in ring]
    tris, roles = [], []
    for i in range(1, n - 1):
        tris += [(0, i + 1, i), (n, n + i, n + i + 1)]
        roles += [0, 2]
    for i in range(n):
        j = (i + 1) % n
        tris += [(i, j, n + j), (i, n + j, n + i)]
        roles += [1, 1]
    return BuildingElement(id=bid, name=bid, params=BuildingParams(vertices=vertices, triangles=tris, face_roles=roles))


def _merged_wall(building: BuildingElement) -> WallElement:
    indices = [i for i, role in enumerate(building.params.face_roles) if role == 1]
    return WallElement(id=f"{building.id}-wall", name="Fassade", building_id=building.id,
                       params=WallParams(start=(0.0, 0.0), end=(1.0, 0.0), thickness=0.2, height=8.0, base_offset=0.0,
                                         justification=WallJustification.CENTER, function=WallFunction.EXTERIOR),
                       evidence={"face_indices": indices, "facade_count": 1})


def _door(building_id: str, a, b, x0: float, x1: float, bottom: float, head: float, key: str = "d0") -> list:
    from samcloud.outdoor_model.buildings import facade_window_elements

    host, opening, window = facade_window_elements(building_id, key, a, b, (x0, a[1]), (x1, a[1]), bottom, head, base_z=bottom - 0.5,
                                                   outward=np.array((0.0, -1.0)))
    door = DoorElement(id=window.id.replace("-window", "-door"), name="Door", building_id=building_id,
                       params=DoorParams(opening_id=opening.id))
    return [host, opening.model_copy(update={"name": "door opening"}), door]


def _scene(*elements):
    from samcloud.drone.contracts import LocalFrame
    from samcloud.outdoor_model.scene import assemble_scene

    return assemble_scene(list(elements), frame=LocalFrame(ORIGIN))


def _lv(points):
    return [[x + ORIGIN[0], y + ORIGIN[1]] for x, y in points]


def _door_bottom(scene, door_id: str) -> float:
    door = scene.elements[door_id]
    opening = scene.elements[door.params.opening_id]
    host = scene.elements[opening.params.host_wall_id]
    return float(host.params.base_offset) + float(opening.params.sill_height)


# ------------------------------------------------------------------------------------------- B3.1 / B3.6 doors, QA 12

def _sloped_building_with_door(door_bottom_above_ground: float):
    building = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 8.0, slope_x=0.1)  # wall bottom 0.0 at x=0, 2.0 at x=20
    # door at x 14.5-15.5 on the south facade: the wall bottom there is 1.5 (the global wall bottom is 0.0)
    bottom = 1.5 + door_bottom_above_ground
    return building, _door(building.id, (0.0, 0.0), (20.0, 0.0), 14.5, 15.5, bottom, bottom + 2.07)


def test_doors_are_seated_on_the_local_wall_bottom_at_their_facade_by_the_scene_assembly():
    building, door_parts = _sloped_building_with_door(0.23)
    scene = _scene(building, _merged_wall(building), *door_parts)
    bottom = _door_bottom(scene, door_parts[2].id)
    assert bottom == pytest.approx(1.5 + 0.02, abs=0.03)  # local wall bottom + embed, not 0.0 (global) and not 1.73
    opening = scene.elements[door_parts[1].id]
    host = scene.elements[opening.params.host_wall_id]
    assert host.params.base_offset + opening.params.sill_height + opening.params.height == pytest.approx(1.73 + 2.07, abs=1e-6)  # head kept


def test_an_upper_floor_door_far_above_the_ground_is_left_alone():
    building, door_parts = _sloped_building_with_door(3.0)
    scene = _scene(building, _merged_wall(building), *door_parts)
    assert _door_bottom(scene, door_parts[2].id) == pytest.approx(4.5, abs=1e-6)


def test_qa_rule_12_uses_the_local_wall_bottom_and_a_seated_door_passes(tmp_path):
    import ifcopenshell

    from samcloud.bim.core.ifc.writer import write_ifc
    from samcloud.drone.qa_cad import _rule_openings
    from samcloud.outdoor_model import buildings as B

    building, door_parts = _sloped_building_with_door(0.23)
    seated = _scene(building, _merged_wall(building), *door_parts)
    path = tmp_path / "seated.ifc"
    write_ifc(seated, path)
    result = _rule_openings(ifcopenshell.open(str(path)), {})
    assert result["ok"], result["offenders"]  # +0.02 at the facade, not "+1.5 m vs the lowest wall point"

    original = B.seat_doors
    try:  # the same door NOT seated is a real finding of +0.23 m (the local reference, not the global wall bottom)
        B.seat_doors = lambda elements, **_k: {"doors": 0}
        building, door_parts = _sloped_building_with_door(0.23)
        floating = _scene(building, _merged_wall(building), *door_parts)
    finally:
        B.seat_doors = original
    path = tmp_path / "floating.ifc"
    write_ifc(floating, path)
    result = _rule_openings(ifcopenshell.open(str(path)), {})
    assert not result["ok"] and any("+0.23" in text or "+0.25" in text for text in result["offenders"]), result["offenders"]


def test_local_wall_bottom_interpolates_along_the_facade_and_ignores_set_back_upper_facades():
    from samcloud.outdoor_model.buildings import local_wall_bottom

    points = np.array([(0, 0, 0.0), (0, 0, 8.0), (4, 0, 0.4), (4, 0, 8.0), (2, 1.0, 5.0)])  # (2, 1.0): a column of a set-back facade
    assert local_wall_bottom(points, (1.0, 0.0), (1.0, 0.0), radius=5.0) == pytest.approx(0.1, abs=1e-6)
    assert local_wall_bottom(points, (3.0, 0.0), (1.0, 0.0), radius=5.0) == pytest.approx(0.3, abs=1e-6)
    assert local_wall_bottom(np.zeros((0, 3)), (0, 0)) is None


def test_an_edit_of_the_building_seats_its_doors_again():
    from samcloud.assistant.domains.outdoor_edits import OutdoorProposal
    from samcloud.assistant.domains.outdoor_scene import EnvSupport

    building, door_parts = _sloped_building_with_door(0.0)
    proposal = OutdoorProposal(_scene(building, _merged_wall(building), *door_parts), support=EnvSupport(config={}))
    proposal.apply({"op": "rebuild_building", "target": "building-1",
                    "params": {"steps": [{"step": "start"}, {"step": "roof", "type": "flat", "eave_z": ORIGIN[2] + 8.0},
                                         {"step": "commit"}]}})
    doors = [e for e in proposal.scene.elements.values() if isinstance(e, DoorElement)]
    assert len(doors) == 1  # the rebuild keeps the door (doors were dropped before)
    assert _door_bottom(proposal.scene, doors[0].id) == pytest.approx(1.5 + 0.02, abs=0.05)


# --------------------------------------------------------------------------------------------- B1 rebuild_building

def _proposal(*elements):
    from samcloud.assistant.domains.outdoor_edits import OutdoorProposal
    from samcloud.assistant.domains.outdoor_scene import EnvSupport

    return OutdoorProposal(_scene(*elements), support=EnvSupport(config={}))


class _RoofCloud:
    """A tiny classified cloud: roof points (LAS 145 flat roof) at ``z`` over a ring."""

    def __init__(self, ring, z_fn, step: float = 0.5) -> None:
        poly = Polygon(ring)
        x0, y0, x1, y1 = poly.bounds
        xs, ys = np.meshgrid(np.arange(x0 + 0.1, x1, step), np.arange(y0 + 0.1, y1, step))
        xy = np.column_stack((xs.ravel(), ys.ravel()))
        import shapely

        xy = xy[shapely.contains_xy(poly, xy[:, 0], xy[:, 1])]
        xyz = np.column_stack((xy, z_fn(xy)))
        order = np.argsort(xyz[:, 0])
        self.xyz = xyz[order]
        self.classes = np.full(len(xyz), 145, dtype=np.int64)


def test_one_call_rebuild_that_fits_the_roof_points_better_is_committed():
    old = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 6.0)  # flat roof at 6 m; the points say 7 m
    cloud = _RoofCloud([(0, 0), (20, 0), (20, 10), (0, 10)], lambda xy: np.full(len(xy), 7.0))
    proposal = _proposal(old)
    changes = proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"steps": [
        {"step": "start"}, {"step": "roof", "type": "flat", "eave_z": ORIGIN[2] + 7.0}, {"step": "commit"}]}}, cloud=cloud)
    assert "rebuilt (flat roof" in changes[0].note
    assert "roof_rmse_m" in changes[0].note  # measured against the roof points
    assert len(proposal.ops) == 1  # one op in the history (the salvage of a QA-rejected turn handles it as one edit)
    assert any("not final yet" in note for note in proposal.notes)


def test_a_worse_rebuild_is_refused_with_the_concrete_measurement_and_the_draft_stays():
    from samcloud.assistant.edits import EditError

    old = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 7.0)
    cloud = _RoofCloud([(0, 0), (20, 0), (20, 10), (0, 10)], lambda xy: np.full(len(xy), 7.0))
    proposal = _proposal(old)
    proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "start"}}, cloud=cloud)
    proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "roof", "type": "flat", "eave_z": ORIGIN[2] + 5.0}},
                   cloud=cloud)
    with pytest.raises(EditError) as error:
        proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "commit"}}, cloud=cloud)
    assert error.value.key == "assistant.outdoor.rebuild_worse"
    assert "roof RMSE 2.00 m vs 0.00 m" in error.value.message and "draft stays" in error.value.message
    status = proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "status"}}, cloud=cloud)
    assert "rebuild draft status" in status[0].note and any("roof RMSE" in note for note in proposal.notes)


def test_the_worse_check_measures_old_and_new_on_the_same_points():
    from samcloud.assistant.domains.outdoor_rebuild import worse_reasons, worse_tolerance

    # a smaller outline that leaves out roof points is not "better": the cover drops
    assert worse_reasons({"roof_rmse_m": 0.1, "roof_cover": 0.5}, {"roof_rmse_m": 0.3, "roof_cover": 0.98})
    # within the point-density tolerance it is not worse
    assert not worse_reasons({"roof_rmse_m": 0.32, "roof_cover": 1.0, "point_spacing_m": 0.1},
                             {"roof_rmse_m": 0.2, "roof_cover": 1.0})
    assert worse_tolerance({"point_spacing_m": 0.5}) == pytest.approx(0.25)
    # a clearly better roof fit outweighs a small geometry-check loss
    assert not worse_reasons({"roof_rmse_m": 0.1, "roof_cover": 1.0, "corners_sharp": 0.9},
                             {"roof_rmse_m": 1.4, "roof_cover": 1.0, "corners_sharp": 0.92})


def test_errors_carry_an_example_call_and_unknown_steps_are_refused():
    from samcloud.assistant.edits import EditError

    proposal = _proposal(_prism([(0, 0), (20, 0), (20, 10), (0, 10)], 6.0))
    with pytest.raises(EditError) as error:
        proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "roof", "type": "flat"}})
    assert "Example call" in error.value.message
    with pytest.raises(EditError) as error:
        proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"steps": [{"step": "commit"}, {"step": "start"}]}})
    assert "must be the last step" in error.value.message


def test_the_draft_survives_a_rejected_turn_in_the_draft_store(tmp_path):
    from samcloud.assistant.domains.outdoor_edits import OutdoorProposal
    from samcloud.assistant.domains.outdoor_scene import EnvSupport

    scene = _scene(_prism([(0, 0), (20, 0), (20, 10), (0, 10)], 6.0))
    first = OutdoorProposal(scene, support=EnvSupport(config={}), project=tmp_path)
    first.apply({"op": "rebuild_building", "target": "building-1", "params": {"steps": [
        {"step": "start"}, {"step": "roof", "type": "flat", "eave_z": ORIGIN[2] + 6.5}]}})
    stored = json.loads((tmp_path / "products" / "assistant" / "site" / "rebuild_drafts.json").read_text(encoding="utf-8"))
    assert "building-1" in stored
    second = OutdoorProposal(scene, support=EnvSupport(config={}), project=tmp_path)  # the turn above was thrown away
    changes = second.apply({"op": "rebuild_building", "target": "building-1", "params": {"step": "commit"}})
    assert changes[0].note.startswith("draft restored") and "rebuilt" in changes[0].note
    assert max(v[2] for v in second.scene.elements["building-1"].params.vertices) == pytest.approx(6.5)


@pytest.fixture
def synthetic_project(tmp_path: Path) -> Path:
    from assistant_outdoor_synthetic import copy_project

    return copy_project(tmp_path)


def _replay_sequence(roof: str) -> list:
    """The call sequence of the real review (building-9: start, footprint, roof, openings, commit) on the synthetic
    building; ``roof`` = "gable" (as measured) or "flat" (worse)."""
    from assistant_outdoor_synthetic import BUILDING, BUILDING_EAVE, BUILDING_RIDGE, FAKE_ORIGIN, lv95, terrain_z
    from test_assistant_agent import call, say

    x0, y0, x1, y1 = BUILDING
    ground = float(terrain_z(x0, y0)) - 0.05
    polygon = [list(lv95(x0, y0)), list(lv95(x1, y0)), list(lv95(x1, y1)), list(lv95(x0, y1))]
    roof_args = ({"type": "gable", "eave_z": ground + BUILDING_EAVE + FAKE_ORIGIN[2], "ridge_z": ground + BUILDING_RIDGE + FAKE_ORIGIN[2],
                  "ridge_direction_deg": 0.0} if roof == "gable" else {"type": "flat", "eave_z": ground + BUILDING_EAVE + FAKE_ORIGIN[2]})
    return [call("rebuild_building", target="building-1", step="start", reason="Skewed outline, edges from 3D lines", evidence="mixed"),
            call("rebuild_building", target="building-1", step="footprint", polygon=polygon, reason="Long edges from 3D roof lines",
                 evidence="mixed"),
            call("rebuild_building", target="building-1", step="roof", reason="3D roof edges measured", evidence="points", **roof_args),
            call("rebuild_building", target="building-1", step="openings", mode="keep", reason="Keep the measured openings"),
            call("rebuild_building", target="building-1", step="commit", reason="Clean outline on measured edges", evidence="mixed"),
            say('REVIEW {"elements": [{"id": "building-1", "verdict": "fixed", "reason": "rebuilt"}], "suggestions": []}')]


def _add_roof_points(project: Path) -> None:
    """The synthetic cloud gets the measured gable roof of the building (LAS 144)."""
    from assistant_outdoor_synthetic import BUILDING, BUILDING_EAVE, BUILDING_RIDGE, terrain_z

    path = project / "products" / "environment" / "cache" / "load.pkl"
    with path.open("rb") as handle:
        pointset, frame = pickle.load(handle)
    x0, y0, x1, y1 = BUILDING
    ground = float(terrain_z(x0, y0)) - 0.05
    xs, ys = np.meshgrid(np.arange(x0 + 0.1, x1, 0.3), np.arange(y0 + 0.1, y1, 0.3))
    ym, half = (y0 + y1) / 2.0, (y1 - y0) / 2.0
    z = ground + BUILDING_EAVE + (BUILDING_RIDGE - BUILDING_EAVE) * (1.0 - np.abs(ys - ym) / half)
    roof = np.column_stack((xs.ravel(), ys.ravel(), z.ravel()))
    pointset.xyz = np.vstack((pointset.xyz, roof))
    pointset.classes = np.concatenate((pointset.classes, np.full(len(roof), 144, pointset.classes.dtype)))
    with path.open("wb") as handle:
        pickle.dump((pointset, frame), handle)


def _run_replay(project: Path, roof: str):
    from test_assistant_agent import FakeProvider, settings_for

    from samcloud.assistant import agent
    from samcloud.assistant.domains.outdoor import OutdoorDomain

    provider = FakeProvider(_replay_sequence(roof))
    domain = OutdoorDomain(project, "site", mode="outdoor")
    result = agent.run_turn(project=project, level_id="site", prompt="Review batch 1/1", selection=[], settings=settings_for("ollama"),
                            creds={}, provider=provider, domain=domain, tier="full", review=True)
    tools = [str(m.content) for m in provider.requests[-1] if m.role == "tool"]
    return result, tools, domain


def test_replay_of_the_real_call_sequence_ends_in_a_commit_and_dxf_equals_ifc(synthetic_project: Path, tmp_path: Path):
    from samcloud.assistant.domains.outdoor_qa import frame_of
    from samcloud.assistant.export_consistency import outdoor_files_consistency
    from samcloud.assistant.history import History
    from samcloud.drone import run_environment as env
    from samcloud.drone.contracts import load_drone_config

    _add_roof_points(synthetic_project)
    result, tools, domain = _run_replay(synthetic_project, "gable")
    assert result.error is None and result.qa is not None and result.qa.ok, result.reply
    assert result.rejected_changes == 0 and result.proposal is not None
    assert '"ok":true' in tools[-1].replace(" ", "") and "rebuilt (gable roof" in tools[-1]
    assert "roof_rmse_m" in tools[-1]  # measured against the project's roof points (the cloud is loaded by the op)
    History.load(synthetic_project, "site", domain.history_backend()).accept(result.proposal, prompt="replay", provider="fake", model="fake")
    rebuilt = domain.load_base().elements["building-1"]
    assert (rebuilt.evidence or {}).get("rebuilt")
    cfg = load_drone_config()
    scene, dxf_result, _qa = env.build_scene_outputs(synthetic_project, cfg, synthetic_project / "products" / "environment" / "cache")
    ifc_path, dxf_path = tmp_path / "o.ifc", tmp_path / "o.dxf"
    env.write_cad_exports(scene, dxf_result, frame_of(scene), cfg, ifc_path, dxf_path)
    consistency = outdoor_files_consistency(dxf_path, ifc_path)
    assert consistency["ok"], consistency["mismatches"]
    assert (scene.elements["building-1"].evidence or {}).get("rebuilt")


def test_replay_with_a_worse_roof_is_refused_with_feedback(synthetic_project: Path):
    _add_roof_points(synthetic_project)
    result, tools, _domain = _run_replay(synthetic_project, "flat")
    commit = tools[-1]
    assert "measures worse" in commit and "roof RMSE" in commit and "draft stays" in commit
    summary = result.summary or []
    assert all(entry.get("after", {}).get("ridge_ln02") == entry.get("before", {}).get("ridge_ln02") for entry in summary
               if entry["element_id"] == "building-1")  # the old building stays


# ------------------------------------------------------------------------------------------ B3.2 / B3.3 GUIDs, psets

def _fence(fid: str, x0: float, y0: float, x1: float, y1: float) -> FenceElement:
    return FenceElement(id=fid, name="Zaun", params=FenceParams(axis=[(x0, y0, 1.2), (x1, y1, 1.2)], height=1.2, bottom_z=[0.0, 0.0]))


def test_every_ifc_entity_has_a_unique_global_id_and_pset_ids_do_not_shift(tmp_path):
    import ifcopenshell

    from samcloud.bim.core.ifc.writer import write_ifc

    def export(extra: list, name: str) -> dict[str, str]:
        scene = _scene(*[_fence(f"fence-{i}", 0, 3.0 * i, 4, 3.0 * i) for i in (18, 24, 34, 47)], *extra)
        path = tmp_path / name
        write_ifc(scene, path)
        model = ifcopenshell.open(str(path))
        guids = [entity.GlobalId for entity in model.by_type("IfcRoot")]
        assert len(guids) == len(set(guids))
        out = {}
        for rel in model.by_type("IfcRelDefinesByProperties"):
            for obj in rel.RelatedObjects:
                if getattr(obj, "Tag", None) == "fence-24":
                    out[rel.RelatingPropertyDefinition.Name] = rel.RelatingPropertyDefinition.GlobalId
        return out

    first = export([], "a.ifc")
    second = export([_fence("fence-1", 10, 0, 14, 0)], "b.ifc")  # one more element before fence-24 in the file
    assert first and first == second


def test_duplicate_global_ids_are_replaced_by_stable_derived_ones():
    import ifcopenshell
    import ifcopenshell.guid

    from samcloud.bim.core.ifc.ids import _unique_guids

    model = ifcopenshell.file(schema="IFC4")
    guid = ifcopenshell.guid.new()
    a = model.createIfcRailing(GlobalId=guid, Name="Zaun")
    b = model.createIfcRailing(GlobalId=guid, Name="Zaun")

    class _Ctx:
        file = model
        warnings: list[str] = []

        def warn(self, text: str) -> None:
            self.warnings.append(text)

    ctx = _Ctx()
    _unique_guids(ctx)
    assert a.GlobalId != b.GlobalId and ctx.warnings


def test_trees_get_stable_ids_from_their_position():
    from samcloud.drone.contracts import TreeInstance
    from samcloud.outdoor_model.vegetation import build_vegetation

    def trees():
        return [TreeInstance(tree_id=i, trunk_xy=(10.0 * i, 5.0), base_z=0.0, height_m=6.0, crown_diameter_m=3.0, trunk_diameter_m=0.3,
                             point_indices=np.arange(500), crown_shape="ellipsoid", status="ok") for i in (1, 2)]

    try:
        first = [e.id for e in build_vegetation(trees(), []).elements]
        second = [e.id for e in build_vegetation(list(reversed(trees())), []).elements]
    except TypeError:
        pytest.skip("TreeInstance signature differs")
    assert len(set(first)) == 2 and sorted(first) == sorted(second)


def test_the_dossier_never_maps_an_element_to_an_ambiguous_or_stale_ifc_entry(tmp_path):
    from samcloud.assistant.dossier import adapters

    props = {
        "GUID-A": {"ifc_class": "IfcRailing", "name": "Zaun", "psets": {"Raumlot_Quality": {"ElementId": "fence-1"}}},
        "GUID-B": {"ifc_class": "IfcRailing", "name": "Zaun", "psets": {"Raumlot_Quality": {"ElementId": "fence-2"}}},
        "GUID-T": {"ifc_class": "IfcGeographicElement", "name": "Baum 0", "psets": {"Raumlot_Quality": {"ElementId": "tree-old"}}},
    }
    adapter = adapters.OutdoorAdapter.__new__(adapters.OutdoorAdapter)
    adapter._props = props
    def item_of(element_id: str, kind: str, label: str, name: str):
        return adapters.Item(id=element_id, kind=kind, type=kind, label=label, ring=np.zeros((0, 2)), z=None, extra={"name": name})

    item = item_of("fence-3", "fence", "Z3", "Zaun")
    assert adapter.ifc(item).get("global_id") in (None, "") or adapter.ifc(item).get("in_ifc") is False  # no "Zaun" guess
    item = item_of("fence-2", "fence", "Z2", "Zaun")
    assert adapter.ifc(item)["global_id"] == "GUID-B"  # found by the element id it carries
    import samcloud.assistant.domains.outdoor_selection as selection

    original = selection.global_id_of
    try:  # a GlobalId whose entry carries another element id (an older export) is not used
        selection.global_id_of = lambda element_id: "GUID-T"
        item = item_of("tree-new", "tree", "B1", "Baum 0")
        assert adapter.ifc(item).get("in_ifc") is False
    finally:
        selection.global_id_of = original


# --------------------------------------------------------------------------------------------------- B3.5 labels

def test_every_wall_and_fence_gets_a_label_also_short_and_crowded_ones():
    from samcloud.drone.contracts import LocalFrame
    from samcloud.outdoor_model import labels as lb

    frame = LocalFrame(ORIGIN)
    fences = [_fence(f"fence-{i}", 0.0, 0.25 * i, 0.5, 0.25 * i) for i in range(6)]  # six 0.5 m stubs 25 cm apart
    walls = [SiteWallElement(id=f"site-wall-{i}", name="Mauer", params=SiteWallParams(
        axis=[(5.0, 0.3 * i), (5.8, 0.3 * i)], footprint=[(5.0, 0.3 * i - 0.1), (5.8, 0.3 * i - 0.1), (5.8, 0.3 * i + 0.1), (5.0, 0.3 * i + 0.1)],
        thickness=0.2, base_z=0.0, top_z=1.0 + 0.1 * i)) for i in range(5)]
    report: dict[str, Any] = {}
    entities = lb.label_entities([*fences, *walls], frame, config={}, report=report)
    assert report["placed"] == {"fence": 6, "site_wall": 5} and not report["skipped"]
    texts = [e["text"] for e in entities["S-FENC-TEXT"] + entities["S-WALL-TEXT"]]
    assert len(entities["S-FENC-TEXT"]) + len(entities["S-WALL-TEXT"]) >= 6 and all("h=" in text for text in texts)


# ------------------------------------------------------------------------------------------ B3.7 site elements on roofs

def test_site_elements_on_a_roof_or_measured_as_a_building_wall_are_dropped_low_ones_stay():
    from samcloud.outdoor_model.scene import DROPPED_ON_BUILDINGS

    building = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 6.0)
    on_roof = FenceElement(id="fence-10", name="Zaun", params=FenceParams(axis=[(5, 5, 6.9), (9, 5, 6.9)], height=1.0, bottom_z=[5.9, 5.9]))
    building_wall = SiteWallElement(id="site-wall-26", name="Mauer", params=SiteWallParams(
        axis=[(2, 2), (2, 8)], footprint=[(1.9, 2), (2.1, 2), (2.1, 8), (1.9, 8)], thickness=0.2, base_z=0.0, top_z=6.0))
    low_wall = SiteWallElement(id="site-wall-1", name="Mauer", params=SiteWallParams(
        axis=[(12, 2), (12, 8)], footprint=[(11.9, 2), (12.1, 2), (12.1, 8), (11.9, 8)], thickness=0.2, base_z=0.0, top_z=1.0))
    outside = FenceElement(id="fence-1", name="Zaun", params=FenceParams(axis=[(25, 0, 1.2), (25, 8, 1.2)], height=1.2, bottom_z=[0.0, 0.0]))
    added = FenceElement(id="assistant-fence-1", name="Zaun", params=FenceParams(axis=[(5, 7, 6.9), (9, 7, 6.9)], height=1.0,
                                                                                    bottom_z=[5.9, 5.9]))
    site = [on_roof, building_wall, low_wall, outside, added]
    scene = _scene(building, *site)
    assert "fence-10" not in scene.elements and "site-wall-26" not in scene.elements
    assert {"site-wall-1", "fence-1", "assistant-fence-1"} <= set(scene.elements)
    assert dict(DROPPED_ON_BUILDINGS) == {"fence-10": "on the roof of building-1", "site-wall-26": "wall of building-1"}


def test_the_dxf_builders_get_the_same_site_elements_as_the_scene():
    from samcloud.drone.contracts import LocalFrame
    from samcloud.outdoor_model.scene import assemble_scene

    building = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 6.0)
    on_roof = FenceElement(id="fence-10", name="Zaun", params=FenceParams(axis=[(5, 5, 6.9), (9, 5, 6.9)], height=1.0, bottom_z=[5.9, 5.9]))
    site = [on_roof]
    assemble_scene([building], site, frame=LocalFrame(ORIGIN))
    assert site == []  # the list the DXF builders draw from lost it too (DXF = IFC)


# ------------------------------------------------------------------------------------- B2 merged building footprints

def test_a_merged_building_with_hairline_gaps_has_one_footprint_in_every_check():
    from samcloud.assistant.quality import outdoor_geometry as G
    from samcloud.assistant.quality.outdoor import OutdoorContext

    left = _prism([(0, 0), (10, 0), (10, 10), (0, 10)], 6.0)
    right = _prism([(10.0004, 0), (20, 0), (20, 10), (10.0004, 10)], 6.0, bid="tmp")
    n = len(left.params.vertices)
    merged = BuildingElement(id="building-1", name="building-1", params=BuildingParams(
        vertices=list(left.params.vertices) + list(right.params.vertices),
        triangles=list(left.params.triangles) + [tuple(v + n for v in t) for t in right.params.triangles],
        face_roles=list(left.params.face_roles) + list(right.params.face_roles)))
    ctx = OutdoorContext(scene=_scene(merged))
    footprint = ctx.building_footprints["building-1"]
    assert footprint.geom_type == "Polygon" and footprint.area == pytest.approx(200.0, abs=0.5)
    holes = G.check_roof_holes(ctx).metrics["buildings"]["building-1"]
    assert holes["footprint_m2"] == pytest.approx(200.0, abs=0.5)


def test_two_buildings_with_a_ground_alley_or_a_height_step_are_not_merged():
    from samcloud.buildings.roof_closure import continuous_roof

    a = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    b = Polygon([(10.8, 0), (20, 0), (20, 10), (10.8, 10)])
    xs, ys = np.meshgrid(np.arange(-1, 21, 0.2), np.arange(-1, 11, 0.2))
    xy = np.column_stack((xs.ravel(), ys.ravel()))
    alley = (xy[:, 0] > 10.0) & (xy[:, 0] < 10.8)
    dsm = np.column_stack((xy, np.where(alley, 0.0, 6.0)))
    decision = continuous_roof(a, b, dsm, lambda q: np.zeros(len(q)))
    assert not decision["merge"]
    b2 = Polygon([(10, 0), (20, 0), (20, 10), (10, 10)])
    step = np.column_stack((xy, np.where(xy[:, 0] < 10.0, 6.0, 9.0)))
    decision = continuous_roof(a, b2, step, lambda q: np.zeros(len(q)))
    assert not decision["merge"] and decision["reason"] == "height step between the roofs"


def test_an_edit_that_also_deletes_an_element_the_recompute_dropped_still_applies_its_other_ops(synthetic_project: Path):
    from assistant_outdoor_synthetic import renumbered_recompute

    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.edits import EditOp
    from samcloud.assistant.history import History

    domain = OutdoorDomain(synthetic_project, "site", mode="outdoor")
    domain.protect_visible = False  # this test is about the replay, not the scan points
    proposal = domain.new_proposal(domain.load_base())
    proposal.apply(EditOp("delete_fence", "fence-0", {}))
    proposal.apply(EditOp("set_curb", "curb-0", {"width": 0.16}))
    edit = History.load(synthetic_project, "site", domain.history_backend()).accept(proposal, prompt="x", provider="fake", model="fake")
    scene = renumbered_recompute(synthetic_project, drop_fence=True)  # the fence is gone in the next run
    history = History.load(synthetic_project, "site", domain.history_backend())
    assert history.edit(edit)["status"] == "active"
    assert scene.elements["curb-3"].params.width == pytest.approx(0.16)


# ------------------------------------------------------------------------------------------------ B5 (Zusatzauftrag)

def _window(building_id: str, a, b, x0: float, x1: float, sill: float, head: float, key: str, outward=(0.0, -1.0)) -> list:
    from samcloud.outdoor_model.buildings import facade_window_elements

    return facade_window_elements(building_id, key, a, b, (x0, a[1]), (x1, a[1]), sill, head, base_z=0.0, outward=np.array(outward))


def test_windows_hidden_behind_the_facade_move_into_the_visible_facade_and_the_share_is_measured():
    from samcloud.outdoor_model.buildings import window_visibility

    building = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 8.0)
    hidden = _window(building.id, (0.0, 1.8), (20.0, 1.8), 2.0, 3.5, 1.0, 2.5, "w0")  # frame 1.8 m inside the south facade
    right = _window(building.id, (0.0, 0.0), (20.0, 0.0), 8.0, 9.5, 1.0, 2.5, "w1")
    before = window_visibility([building, *hidden, *right])
    assert before["visible"] == 1 and before["hidden"] == [hidden[2].id]
    scene = _scene(building, *hidden, *right)
    after = window_visibility(list(scene.elements.values()))
    assert after["share"] == 1.0
    host = scene.elements[hidden[0].id]
    assert host.params.start[1] == pytest.approx(0.07, abs=0.01)  # the frame 7 cm behind the visible facade


def test_a_window_off_a_host_whose_other_openings_are_right_gets_its_own_host():
    from samcloud.outdoor_model.buildings import place_openings_in_facade

    building = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 8.0, slope_x=0.0)
    host, ok_opening, ok_window = _window(building.id, (0.0, 0.07), (20.0, 0.07), 2.0, 3.5, 1.0, 2.5, "w0")
    _h, off_opening, off_window = _window(building.id, (0.0, 0.07), (20.0, 0.07), 8.0, 9.5, 1.0, 2.5, "w1")
    off_opening.params = off_opening.params.model_copy(update={"host_wall_id": host.id})
    start = host.params.start
    # the second window lies on the same host, but the facade at its place is 1.5 m further out (an annex front)
    annex = _prism([(7, -1.5), (11, -1.5), (11, 0.0), (7, 0.0)], 8.0, bid="building-1-annex")
    merged = BuildingElement(id="building-1", name="b", params=BuildingParams(
        vertices=list(building.params.vertices) + list(annex.params.vertices),
        triangles=list(building.params.triangles) + [tuple(v + len(building.params.vertices) for v in t) for t in annex.params.triangles],
        face_roles=list(building.params.face_roles) + list(annex.params.face_roles)))
    result = place_openings_in_facade([merged, host, ok_opening, ok_window, off_opening, off_window])
    assert len(result["new_hosts"]) == 1 and off_opening.params.host_wall_id == result["new_hosts"][0][0].id
    assert ok_opening.params.host_wall_id == host.id and host.params.start == start  # the right window stays


def test_windows_never_reach_into_the_ground():
    from samcloud.outdoor_model.buildings import lift_windows_above_ground

    building = _prism([(0, 0), (20, 0), (20, 10), (0, 10)], 8.0)
    host, opening, window = _window(building.id, (0.0, 0.07), (20.0, 0.07), 2.0, 3.5, 0.1, 2.5, "w0")
    assert lift_windows_above_ground([building, host, opening, window])["windows"] == 1
    assert host.params.base_offset + opening.params.sill_height == pytest.approx(0.42, abs=1e-6)
    assert host.params.base_offset + opening.params.sill_height + opening.params.height == pytest.approx(2.5)


def test_facade_outlines_and_roof_edges_have_no_extra_edges_in_the_dxf():
    from samcloud.drone.contracts import LocalFrame
    from samcloud.outdoor_model.buildings import extra_edge_count, to_dxf_entities

    ring = [(0, 0), (5, 0.001), (10, 0), (20, 0.02), (20, 10), (10, 10), (0, 10), (0, 5)]  # collinear facade pieces
    building = _prism(ring, 6.0)
    assert extra_edge_count(np.asarray(ring)) == 4
    out = to_dxf_entities([building], LocalFrame(ORIGIN))
    outline = out["S-BLDG"][0]["points"]
    assert len(outline) == 4 and extra_edge_count(np.asarray(outline)) == 0
    for chain in out.get("S-BLDG-ROOF-EDGE", []):
        assert extra_edge_count(np.asarray(chain["points"]), bool(chain["closed"])) == 0


def test_a_noisy_bevelled_rectangle_becomes_a_rectangle_an_l_and_an_arc_stay():
    import math

    from samcloud.buildings.outline_clean import clean_outline, rectangle_of

    rng = np.random.default_rng(1)
    corners = [(0, 0), (18.8, 0), (19.4, 0.3), (20, 1.2), (20, 10), (0, 10.1), (0, 0.6)]
    noisy = Polygon([(x + rng.normal(0, 0.03), y + rng.normal(0, 0.03)) for x, y in corners])
    cleaned, report = clean_outline(noisy)
    assert len(cleaned.exterior.coords) == 5 and not report["arcs"]
    turns = np.asarray(cleaned.exterior.coords)[:-1]
    edges = np.diff(np.vstack([turns, turns[:1]]), axis=0)
    assert all(abs(float(edges[i] @ edges[(i + 1) % 4])) < 1e-6 for i in range(4))  # right angles
    ell = Polygon([(0, 0), (20, 0), (20, 5), (10, 5), (10, 10), (0, 10)])
    assert rectangle_of(ell) is None and len(clean_outline(ell)[0].exterior.coords) == 7
    arc = [(0, 0), (17, 0)] + [(17 + 3 * math.sin(a), 3 - 3 * math.cos(a)) for a in np.linspace(0.15, math.pi / 2 - 0.15, 8)] + \
          [(20, 3), (20, 10), (0, 10)]
    assert rectangle_of(Polygon(arc)) is None and clean_outline(Polygon(arc))[1]["arcs"]


def test_road_markings_are_clean_and_lie_just_above_the_road_surface():
    from samcloud.outdoor_model.civil import MARKING_LIFT_M, clean_marking_points

    xs = np.arange(0.0, 3.0, 0.04)
    stairs = [(x, 0.0 + (0.04 if i % 2 else 0.0), -0.01) for i, x in enumerate(xs)] + \
             [(x, 0.15 + (0.04 if i % 2 else 0.0), -0.01) for i, x in enumerate(xs[::-1])]  # a raster-stair bar
    surface = lambda xy: np.full(len(xy), 0.0)  # noqa: E731 - the road surface at 0
    area = clean_marking_points(np.asarray(stairs), True, surface)
    assert len(area) == 4 and np.allclose(area[:, 2], MARKING_LIFT_M)  # a rectangle above the road, not in it
    line = clean_marking_points(np.asarray([(x, 0.002 * (i % 2), -0.02) for i, x in enumerate(np.arange(0, 5, 0.1))]), False, surface)
    assert len(line) == 2 and np.all(line[:, 2] > 0.0)


def test_a_rectangular_building_mesh_gets_sharp_right_angles_an_l_mesh_stays():
    from samcloud.outdoor_model.buildings import rectangular_outline_vertices

    ring = [(0, 0), (6, 0.05), (12, -0.04), (18.8, 0), (19.4, 0.3), (20, 1.2), (20, 10), (10, 10.05), (0, 10)]
    building = _prism(ring, 6.0)
    squared = rectangular_outline_vertices(np.asarray(building.params.vertices), np.asarray(building.params.triangles),
                                           np.asarray(building.params.face_roles))
    assert squared is not None
    plan = {tuple(np.round(p[:2], 3)) for p in squared}
    assert (20.0, 0.0) in plan or any(abs(x - 20.0) < 0.06 and abs(y) < 0.06 for x, y in plan)  # the bevel became a corner
    ell = _prism([(0, 0), (20, 0), (20, 5), (10, 5), (10, 10), (0, 10)], 6.0)
    assert rectangular_outline_vertices(np.asarray(ell.params.vertices), np.asarray(ell.params.triangles),
                                        np.asarray(ell.params.face_roles)) is None


def test_score_guard_vetoes_say_what_would_pass():
    from samcloud.assistant.score_guard import Regression, would_pass

    text = Regression("photo.hard_limit", "Hard geometry limit", 1.0, 0.0, 3, "turn 3",
                      "site-wall-26: depth evidence got worse: deleted although depth 0.68 in 8 views confirmed it", ["site-wall-26"]).text()
    assert "would pass: keep the element" in text
    assert would_pass("outdoor.object_point_fit", "manhole-8 61 cm from its points", 0.92).startswith("an edit that keeps outdoor.object_point_fit at 0.92")


def test_qa_findings_no_tool_can_fix_are_marked_not_correctable():
    from samcloud.assistant.agent import not_correctable_note, uncorrectable_findings

    doors = [{"check": "12_openings", "subject": "outdoor", "detail": {}}]
    assert uncorrectable_findings(doors) and "cannot be corrected" in not_correctable_note(doors)
    assert not uncorrectable_findings(doors + [{"check": "18_terrain_flush_at_pavement", "subject": "outdoor"}])
    assert not uncorrectable_findings([{"check": "12_openings_extra", "subject": "outdoor"}])  # exact ids, no substrings
    assert uncorrectable_findings([{"check": "13_ids", "subject": "outdoor"}, {"check": "qa_failed", "subject": "outdoor"}])
    assert not uncorrectable_findings([])


def test_the_review_prompt_names_the_one_call_mode_and_the_status_step():
    from samcloud.assistant.prompts_review import REBUILD_HINT

    assert "steps:" in REBUILD_HINT and '"status"' in REBUILD_HINT


def test_a_rectangular_roof_outline_is_squared_before_the_mesh_and_the_overhang_stays_parallel():
    import math

    from samcloud.buildings.partition import Partition, _adjacency
    from samcloud.buildings.reconstruct import _squared_model
    from samcloud.drone.contracts import RoofPlane

    rng = np.random.default_rng(3)
    corners = [(0, 0), (18.8, 0), (19.4, 0.3), (20, 1.2), (20, 10), (0, 10)]
    dense = []
    for a, b in zip(corners, corners[1:] + corners[:1]):
        for t in np.linspace(0, 1, 5, endpoint=False):
            dense.append((a[0] + (b[0] - a[0]) * t + rng.normal(0, 0.03), a[1] + (b[1] - a[1]) * t + rng.normal(0, 0.03)))
    outline = Polygon(dense).buffer(0)
    left, right = outline.intersection(Polygon([(-1, -1), (10, -1), (10, 12), (-1, 12)])), outline.intersection(Polygon([(10, -1), (21, -1), (21, 12), (10, 12)]))
    cells = [left, right]
    partition = Partition(cells, _adjacency(cells), outline)
    plane = RoofPlane(np.array((0.0, 0.0, 1.0)), -6.0, np.arange(0), 0.0, slope_deg=0.0)
    from samcloud.buildings.extrude import extrude_lod22

    mesh = extrude_lod22(partition, np.array([1, 1]), [plane], outline, 0.0)
    xs, ys = np.meshgrid(np.arange(0.5, 20, 1.0), np.arange(0.5, 10, 1.0))
    check = np.column_stack((xs.ravel(), ys.ravel(), np.full(xs.size, 6.0)))
    moved, rect, vertices, faces, roles, report, info = _squared_model(partition, np.array([1, 1]), [plane], outline, mesh[:2],
                                                                        {"rmse": 0.0}, 0.0, None, 0.15, check, None)
    assert info["applied"], info
    assert len(rect.exterior.coords) == 5 and rect.area == pytest.approx(200.0, abs=1.5)
    ring = np.asarray(rect.exterior.coords)[:-1]
    edges = np.diff(np.vstack([ring, ring[:1]]), axis=0)
    assert all(abs(float(edges[i] @ edges[(i + 1) % 4])) < 1e-6 for i in range(4))
    plan = np.asarray(vertices)[:, :2]
    assert all(rect.exterior.distance(__import__("shapely").geometry.Point(*p)) < 1e-6 or rect.contains(__import__("shapely").geometry.Point(*p))
               for p in plan)
    ell = Polygon([(0, 0), (20, 0), (20, 5), (10, 5), (10, 10), (0, 10)])
    part = Partition([ell], [], ell)
    result = _squared_model(part, np.array([1]), [plane], ell, extrude_lod22(part, np.array([1]), [plane], ell, 0.0)[:2],
                            {"rmse": 0.0}, 0.0, None, 0.15, check, None)
    assert result[0] is None and result[-1]["reason"] == "not a rectangle"
    assert math.isfinite(rect.area)


def test_a_bevel_left_in_the_building_outline_becomes_a_sharp_corner():
    from samcloud.outdoor_model.buildings import sharpen_outline_corners

    ring = [(0, 0), (19.0, 0), (19.6, 0.4), (20, 1.0), (20, 10), (6, 10), (0, 10)]  # a bevel at (20, 0)
    building = _prism(ring, 6.0)
    v, f, r = (np.asarray(building.params.vertices), np.asarray(building.params.triangles), np.asarray(building.params.face_roles))
    out = sharpen_outline_corners(v, f, r)
    assert out is not None and any(abs(x - 20.0) < 1e-6 and abs(y) < 1e-6 for x, y, _z in out)


def test_without_door_evidence_no_door_is_made_and_a_rebuild_keeps_existing_doors():
    """run9 has no doors because the probe ran without the GPU photo detector and the cloud has no door-class points;
    a rebuild re-hosts the doors it finds (``_rehost_windows``)."""
    from samcloud.assistant.domains.outdoor_edits import OutdoorProposal
    from samcloud.assistant.domains.outdoor_scene import EnvSupport

    building, door_parts = _sloped_building_with_door(0.0)
    proposal = OutdoorProposal(_scene(building, _merged_wall(building), *door_parts), support=EnvSupport(config={}))
    proposal.apply({"op": "rebuild_building", "target": "building-1", "params": {"steps": [
        {"step": "start"}, {"step": "footprint", "polygon": _lv([(0, 0), (20, 0), (20, 10), (0, 10)])}, {"step": "commit"}]}})
    doors = [e for e in proposal.scene.elements.values() if isinstance(e, DoorElement)]
    assert len(doors) == 1 and doors[0].id.endswith("-door")
