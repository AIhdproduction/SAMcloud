# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The review never removes what the scan shows (samcloud.assistant.visible_guard): visible walls, furniture and openings
stay; phantoms, proven duplicates, mirror images and loose items may go; the user's own chat edits are not affected."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from assistant_synthetic import CHAIR_BOX, FLOOR_Z, LEVEL_ID, _rect, _wall, make_cloud_points, make_plan, make_project
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditError, EditOp, Proposal, find_element
from samcloud.assistant.pointcloud import ProjectCloud
from samcloud.assistant.visible_guard import KEY
from samcloud.bim.plan_model import PlanFurniture


def _cloud(extra: np.ndarray | None = None, code: int = 17, keep: Any = None) -> ProjectCloud:
    points = make_cloud_points(make_plan())
    xyz, cls = points["xyz"], points["cls"]
    if keep is not None:
        mask = keep(xyz)
        xyz, cls = xyz[mask], cls[mask]
    if extra is not None:
        xyz, cls = np.vstack((xyz, extra)), np.concatenate((cls, np.full(len(extra), code, np.uint8)))
    return ProjectCloud(xyz, cls, units_per_metre=1.0, floor_z=FLOOR_Z, ceiling_z=2.80)


def _proposal(plan: Any, cloud: ProjectCloud | None) -> Proposal:
    proposal = Proposal(plan)
    proposal.visible_cloud = lambda: cloud
    return proposal


def _refused(plan: Any, cloud: ProjectCloud, *ops: EditOp) -> None:
    proposal = _proposal(plan, cloud)
    for op in ops[:-1]:
        proposal.apply(op)
    with pytest.raises(EditError) as error:
        proposal.apply(ops[-1])
    assert error.value.key.startswith(KEY) and "set_furniture_class" in error.value.message
    assert error.value.params["points"] or "open hole" in error.value.message  # never "0 points cover 100 %"
    assert len(proposal.ops) == len(ops) - 1  # nothing changed


def _box(item_id: str, x0: float, x1: float, y0: float, y1: float, height: float) -> PlanFurniture:
    return PlanFurniture(item_id, 9, "Stuhl", "chair", None, "A-FURN", _rect(x0, y0, x1, y1), z_min=FLOOR_Z, z_max=FLOOR_Z + height,
                         z_source="instance_bbox", confidence=0.5, default_height_m=height)


@pytest.mark.parametrize("op", [EditOp("delete_furniture", "F001", {}), EditOp("delete_wall", "W005", {}),
                                EditOp("delete_opening", "O001", {}), EditOp("delete_opening", "O002", {}),
                                EditOp("delete_furniture", "F001", {"because": "person_or_movable"}),
                                EditOp("delete_furniture", "F001", {"because": "reflection"}),
                                EditOp("apply_to_kind", None, {"kind": "furniture", "op": "delete_furniture"})])
def test_a_visible_element_is_not_removed(op: EditOp) -> None:
    _refused(make_plan(), _cloud(), op)


def test_a_flat_spot_below_the_ceiling_stays() -> None:
    plan = make_plan()
    plan.ceiling_objects.append({"id": "C009", "label": "Spot", "footprint": _rect(5.0, 2.0, 5.3, 2.3), "z_min": 2.72, "z_max": 2.77})
    rng = np.random.default_rng(1)
    spot = np.column_stack((rng.uniform(5.0, 5.3, 300), rng.uniform(2.0, 2.3, 300), rng.uniform(2.72, 2.77, 300)))
    _refused(plan, _cloud(spot), EditOp("delete_ceiling_object", "C009", {}))
    _proposal(plan, _cloud()).apply(EditOp("delete_ceiling_object", "C009", {}))  # nothing there: a phantom


def test_a_phantom_may_go() -> None:
    plan = make_plan()
    plan.walls.append(_wall("W006", (4.1, 3.4), (7.85, 3.4), 0.12, "interior"))  # through the empty east room
    plan.furniture.append(_box("F002", 6.7, 7.3, 3.7, 4.3, 0.8))
    cloud = _cloud()
    proposal = _proposal(plan, cloud)
    proposal.apply(EditOp("delete_wall", "W006", {}))
    proposal.apply(EditOp("delete_furniture", "F002", {}))
    assert find_element(proposal.plan, "W006") is None and find_element(proposal.plan, "F002") is None


def test_an_invented_opening_in_a_closed_wall_may_go() -> None:
    plan = make_plan()
    extra = copy.deepcopy(plan.openings[1])
    extra.id, extra.center = "O003", [6.0, 0.0]  # the wall is closed there
    plan.openings.append(extra)
    proposal = _proposal(plan, _cloud())
    proposal.apply(EditOp("delete_opening", "O003", {}))
    assert find_element(proposal.plan, "O003") is None


def _window_veto(plan, cloud, key):
    from samcloud.assistant.score_guard import ScoreGuard

    guard = ScoreGuard(project=Path("."), scope=LEVEL_ID, kind="indoor", domain=None, score=lambda _: None, log=lambda _: None)
    guard._cloud = cloud
    after = copy.deepcopy(plan)
    after.openings = [item for item in after.openings if item.id != key]
    return guard._hard_vetoes({key}, plan, after)


@pytest.mark.parametrize("offset", [0, 0.08])
def test_duplicate_window_on_the_same_or_nearly_coincident_wall(offset):
    plan = make_plan()
    twin = copy.deepcopy(plan.openings[1])
    twin.id, twin.center, twin.width_m = "O003", [2.1, offset], 0.95
    if offset:
        plan.walls.append(_wall("W006", (0, offset), (8, offset), 0.30, "exterior"))
        twin.host_wall_id = "W006"
        twin.axis_angle = np.pi + 0.1
    plan.openings.append(twin)
    assert not _window_veto(plan, None, twin.id)
    _proposal(plan, None).apply(EditOp("delete_opening", twin.id, {}))
    twin.center[0] += 0.32
    lost = twin.center[0] - 2 + 0.475 * abs(np.cos(twin.axis_angle)) - 0.6
    assert f"{lost:.2f} m" in _window_veto(plan, None, twin.id)[twin.id]


@pytest.mark.parametrize("case", ["hole", "empty", "wall", "glass", "light", "exterior"])
def test_only_continuous_wall_without_window_evidence_allows_removal(case):
    plan = make_plan()
    window = plan.openings[1]
    if case != "hole":
        window.center = [6.0, 0.0]
    if case in ("light", "exterior"):
        window.evidence = case
    cloud = _cloud(keep=lambda xyz: xyz[:, 1] > 1) if case == "empty" else _cloud()
    if case == "glass":
        cloud = _cloud(np.array([[6, 0, FLOOR_Z + 1.2]]), code=6)
    op = EditOp("delete_opening", window.id, {})
    assert bool(_window_veto(plan, cloud, window.id)) == (case != "wall")
    if case == "wall":
        _proposal(plan, cloud).apply(op)
    else:
        with pytest.raises(EditError):
            _proposal(plan, cloud).apply(op)


def test_a_proven_duplicate_may_go_once_but_the_last_one_stays() -> None:
    plan = make_plan()
    twin = copy.deepcopy(plan.furniture[0])
    twin.id = "F002"
    plan.furniture.append(twin)
    cloud = _cloud()
    proposal = _proposal(plan, cloud)
    proposal.apply(EditOp("delete_furniture", "F002", {}))
    assert [item.id for item in proposal.plan.furniture] == ["F001"]
    _refused(plan, cloud, EditOp("delete_furniture", "F002", {}), EditOp("delete_furniture", "F001", {}))


def test_merging_and_converting_pass_because_the_points_stay_explained() -> None:
    plan = make_plan()
    plan.walls[0] = _wall("W001", (0.0, 0.0), (5.0, 0.0), 0.30, "exterior")
    plan.walls.append(_wall("W006", (5.0, 0.0), (8.0, 0.0), 0.30, "exterior"))
    proposal = _proposal(plan, _cloud())
    proposal.apply(EditOp("merge_walls", "W001", {"other": "W006"}))
    assert find_element(proposal.plan, "W006") is None


def test_loose_items_may_go_only_with_such_points() -> None:
    plan = make_plan()
    x0, x1, y0, y1 = CHAIR_BOX
    plan.furniture.append(_box("F002", x0, x1, y0, y1, 0.92))
    chair = lambda xyz: ~((xyz[:, 0] > x0 - 0.05) & (xyz[:, 0] < x1 + 0.05) & (xyz[:, 1] > y0 - 0.05) & (xyz[:, 1] < y1 + 0.05)
                          & (xyz[:, 2] > FLOOR_Z + 0.02) & (xyz[:, 2] < 2.7))
    rng = np.random.default_rng(1)
    heap = np.column_stack((rng.uniform(x0, x1, 600), rng.uniform(y0, y1, 600), rng.uniform(FLOOR_Z + 0.1, FLOOR_Z + 0.9, 600)))
    loose = _cloud(heap, code=1, keep=chair)
    _refused(plan, loose, EditOp("delete_furniture", "F002", {}))
    proposal = _proposal(plan, loose)
    proposal.apply(EditOp("delete_furniture", "F002", {"because": "person_or_movable"}))
    assert find_element(proposal.plan, "F002") is None


def test_a_mirror_image_may_go_as_a_reflection() -> None:
    """The table of the west room seen again behind the outer west wall."""
    plan = make_plan()
    points = make_cloud_points(plan)
    table = points["xyz"][points["instance"] == 5].copy()
    table[:, 0] = -table[:, 0]
    cloud = _cloud(table)
    plan.furniture.append(_box("F002", -2.2, -1.0, 1.0, 1.8, 0.75))
    _refused(plan, cloud, EditOp("delete_furniture", "F002", {}))  # the reason has to be named
    proposal = _proposal(plan, cloud)
    proposal.apply(EditOp("delete_furniture", "F002", {"because": "reflection"}))
    assert [item.id for item in proposal.plan.furniture] == ["F001"]


def test_replacing_works_in_the_right_order(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=True)
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    delete = EditOp("delete_furniture", "F001", {})
    from samcloud.assistant.history import indoor_backend
    from samcloud.assistant.service import AssistantService

    chat = AssistantService(project, LEVEL_ID)
    chat._work_domain().new_proposal(base).apply(delete)  # the chat: the user's decision
    for replay in (False, True):  # every automatic way, also ops that are applied again
        with pytest.raises(EditError):
            domain.new_proposal(base).apply(delete, replay=replay)
    indoor_backend().new_proposal(base).apply(delete, replay=True)  # the history replays what was accepted
    proposal = domain.new_proposal(base)
    cloud = ProjectCloud.load(project, LEVEL_ID, base)
    proposal.apply(EditOp("add_furniture", None, {"box": {"x": [0.9, 2.3], "y": [0.9, 1.9]}, "kind": "table"}), cloud=cloud)
    proposal.apply(delete)
    assert len(proposal.plan.furniture) == 1


@pytest.mark.parametrize("op", [EditOp("delete_furniture", "F001", {}), EditOp("delete_wall", "W005", {}), EditOp("delete_opening", "O002", {}),
                                EditOp("resize_furniture", "F001", {"width_m": 0.05, "depth_m": 0.05, "height_m": 0.05})])
def test_without_a_readable_cloud_removals_are_refused_and_said(op: EditOp) -> None:
    from samcloud.assistant.visible_guard import KEY_NO_CLOUD

    with pytest.raises(EditError, match="cannot be read") as error:
        _proposal(make_plan(), None).apply(op)
    assert error.value.key == KEY_NO_CLOUD


def test_without_a_cloud_small_corrections_and_duplicates_still_work() -> None:
    plan = make_plan()
    twin = copy.deepcopy(plan.furniture[0])
    twin.id = "F002"
    plan.furniture.append(twin)
    proposal = _proposal(plan, None)
    proposal.apply(EditOp("delete_furniture", "F002", {}))
    proposal.apply(EditOp("move_furniture", "F001", {"dx_m": 0.1, "dy_m": 0.0}))
    proposal.apply(EditOp("set_wall_thickness", "W005", {"thickness_m": 0.14}))


BLOCK = {"name_de": "Block", "name_en": "Block", "category": "building_part"}


@pytest.mark.parametrize("op", [EditOp("resize_furniture", "F001", {"width_m": 0.05, "depth_m": 0.05, "height_m": 0.05}),
                                EditOp("resize_furniture", "F001", {"width_m": 0.2, "depth_m": 0.2, "height_m": 0.2}),
                                EditOp("move_furniture", "F001", {"dx_m": 2.0, "dy_m": 0}),
                                EditOp("set_wall_height", "W005", {"height_m": 0.3}),
                                EditOp("extend_wall", "W003", {"end_m": -6.0}),
                                EditOp("set_opening", "O001", {"width_m": 0.3}),
                                EditOp("set_opening", "O001", {"head_m": 0.15})])
def test_a_visible_element_is_not_shrunk_or_moved_away(op: EditOp) -> None:
    _refused(make_plan(), _cloud(), op)


def _around(plan: Any, size: list[float]) -> EditOp:
    ring = np.asarray(plan.furniture[0].footprint, float)
    middle = (ring.min(axis=0) + ring.max(axis=0)) / 2.0
    return EditOp("add_custom_element", None, {**BLOCK, "placement": {"x": float(middle[0]), "y": float(middle[1])},
                                               "parts": [{"type": "box", "size": size, "at": [0, 0, 0]}]})


@pytest.mark.parametrize("size", [[2.0, 2.0, 2.4], [2.0, 2.0, 0.76], [1.25, 0.85, 2.4]])
def test_an_invented_body_does_not_explain_the_points_inside_it(size: list[float]) -> None:
    plan = make_plan()
    _refused(plan, _cloud(), _around(plan, size), EditOp("delete_furniture", "F001", {}))


def test_a_body_that_fits_the_points_replaces_the_old_one() -> None:
    plan = make_plan()
    proposal = _proposal(plan, _cloud())
    proposal.apply(_around(plan, [1.25, 0.85, 0.76]))
    proposal.apply(EditOp("delete_furniture", "F001", {}))
    assert [item.id for item in proposal.plan.furniture] != ["F001"] and len(proposal.plan.furniture) == 1


def test_a_block_of_an_earlier_turn_does_not_explain_the_table_either() -> None:
    plan = make_plan()
    first = _proposal(plan, _cloud())
    first.apply(_around(plan, [2.0, 2.0, 2.4]))
    _refused(first.plan, _cloud(), EditOp("delete_furniture", "F001", {}))


def test_small_steps_do_not_add_up_to_a_removal() -> None:
    plan = make_plan()
    cloud, current = _cloud(), plan
    with pytest.raises(EditError):
        for width in (1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
            proposal = _proposal(current, cloud)
            proposal.visible_start = plan
            proposal.apply(EditOp("resize_furniture", "F001", {"width_m": width}))
            current = proposal.plan


def test_a_small_shift_is_left_to_the_other_checks_but_shifts_do_not_add_up() -> None:
    plan = make_plan()
    proposal = _proposal(plan, _cloud())
    proposal.visible_start = plan
    proposal.apply(EditOp("move_furniture", "F001", {"dx_m": 0.3, "dy_m": 0.0}))
    with pytest.raises(EditError):
        proposal.apply(EditOp("move_furniture", "F001", {"dx_m": 0.3, "dy_m": 0.0}))
    _refused(make_plan(), _cloud(), EditOp("move_wall", "W005", {"offset_m": 0.3}))  # a thin wall leaves its points at once


def test_real_corrections_of_size_and_place_pass() -> None:
    plan = make_plan()
    item = plan.furniture[0]
    ring = np.asarray(item.footprint, float)
    low, high = ring.min(axis=0), ring.max(axis=0)
    item.footprint = _rect(low[0] - 0.4, low[1] - 0.4, high[0] + 0.4, high[1] + 0.4)  # modelled far too large
    wide = copy.deepcopy(plan)
    size = [float(v) for v in high - low]
    proposal = _proposal(wide, _cloud())
    proposal.apply(EditOp("resize_furniture", "F001", {"width_m": size[0], "depth_m": size[1]}))
    item.footprint = _rect(low[0] + 0.6, low[1] + 0.3, high[0] + 0.6, high[1] + 0.3)  # beside its points
    proposal = _proposal(plan, _cloud())
    proposal.apply(EditOp("move_furniture", "F001", {"dx_m": -0.6, "dy_m": -0.3}))
    door = make_plan()
    door.openings[0].width_m += 0.8  # half of it is closed wall
    door = _proposal(door, _cloud())
    door.apply(EditOp("set_opening", "O001", {"width_m": make_plan().openings[0].width_m}))
    wall = make_plan()
    wall.walls[4].height_m = 2.6
    _proposal(wall, _cloud(keep=lambda xyz: xyz[:, 2] < FLOOR_Z + 1.2)).apply(EditOp("set_wall_height", "W005", {"height_m": 1.2}))


def test_outdoors_shrinking_and_moving_are_measured_too(tmp_path: Path) -> None:
    from assistant_outdoor_synthetic import TREE_1, make_outdoor_project
    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.domains.outdoor_selection import kind_of

    domain = OutdoorDomain(make_outdoor_project(tmp_path), "site", mode="outdoor")
    scene = domain.load_base()
    fence = next(item for item in scene.elements.values() if kind_of(item) == "fence")
    tree = scene.elements[TREE_1["id"]]
    crown, height = float(tree.params.crown_diameter), float(tree.params.height)
    for op in (EditOp("move_tree", tree.id, {"dx_m": 2.5 * crown, "dy_m": 0.0}), EditOp("set_tree", tree.id, {"height": 0.3 * height}),
               EditOp("set_tree", tree.id, {"crown_diameter": 0.5}), EditOp("set_fence", fence.id, {"height": 0.3}),
               EditOp("offset_fence", fence.id, {"distance_m": 3.0})):
        with pytest.raises(EditError) as error:
            domain.new_proposal(scene).apply(op)
        assert error.value.key.startswith(KEY), op
    low = tree.model_copy(update={"params": tree.params.model_copy(update={"height": 1.6, "crown_diameter": 2.0})})
    bush = scene.model_copy(update={"elements": {**scene.elements, tree.id: low}})
    keep = OutdoorDomain(domain.project, "site", mode="outdoor")  # a conversion keeps the place and the size
    converted = keep.new_proposal(bush)
    converted.apply(EditOp("convert_tree_to_shrub", tree.id, {}))
    assert tree.id not in converted.plan.elements
    big = tree.model_copy(update={"params": tree.params.model_copy(update={"crown_diameter": 2.0 * crown, "height": 1.5 * height})})
    grown = scene.model_copy(update={"elements": {**scene.elements, tree.id: big}})
    fresh = OutdoorDomain(domain.project, "site", mode="outdoor")
    fresh.new_proposal(grown).apply(EditOp("set_tree", tree.id, {"crown_diameter": crown, "height": height}))  # a real correction


# --------------------------------------------------------------------------------------------------------------- outdoors

def test_outdoors_a_scanned_tree_and_fence_stay_and_a_phantom_may_go(tmp_path: Path) -> None:
    from assistant_outdoor_synthetic import TREE_1, make_outdoor_project
    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.domains.outdoor_selection import kind_of

    domain = OutdoorDomain(make_outdoor_project(tmp_path), "site", mode="outdoor")
    domain.protect_visible = True
    scene = domain.load_base()
    fence = next(item.id for item in scene.elements.values() if kind_of(item) == "fence")
    for name, target in (("delete_tree", TREE_1["id"]), ("delete_fence", fence)):
        with pytest.raises(EditError) as error:
            domain.new_proposal(scene).apply(EditOp(name, target, {}))
        assert error.value.key.startswith(KEY)
    tree = scene.elements[TREE_1["id"]]
    ghost = tree.model_copy(update={"id": "ghost", "params": tree.params.model_copy(update={"trunk_xy": (20.0, 32.0)})})
    haunted = scene.model_copy(update={"elements": {**scene.elements, "ghost": ghost}})
    proposal = domain.new_proposal(haunted)
    proposal.apply(EditOp("delete_tree", "ghost", {}))
    assert "ghost" not in proposal.plan.elements


@pytest.mark.parametrize("trimmed, beside, goes", [(0.9, True, True), (0.9, False, False), (0.6, True, False), ("moved", True, False)])
def test_an_edge_trimmed_off_a_window_before_is_not_lost_again_when_the_rest_goes(trimmed, beside, goes) -> None:
    from samcloud.assistant.visible_guard import window_losses

    start = make_plan()
    window = start.openings[1]
    x, width = float(window.center[0]), float(window.width_m)
    last = copy.deepcopy(start)
    if trimmed == "moved":  # onto the other window: its own place is bare
        last.openings[1].center = [x + 1.5 * width, 0.0]
    else:
        last.openings[1].width_m = trimmed * width
        last.openings[1].center = [x - (1 - trimmed) / 2 * width, 0.0]
    if beside:  # another window takes what is left of it, not the trimmed edge
        other = copy.deepcopy(last.openings[1])
        other.id, other.width_m = "O009", other.width_m + 0.02
        last.openings.append(other)
    after = copy.deepcopy(last)
    after.openings = [item for item in after.openings if item.id != window.id]
    assert window_losses(start, after, None, only={window.id})[window.id] > 0.05
    assert (sum(window_losses(start, after, None, only={window.id}, last=last).values()) <= 0.05) == goes
