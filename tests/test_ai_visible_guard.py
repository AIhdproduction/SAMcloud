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
    assert error.value.key == KEY and "set_furniture_class" in error.value.message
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
    domain.new_proposal(base).apply(delete)  # the chat: the user's decision
    domain.protect_visible = True
    with pytest.raises(EditError):
        domain.new_proposal(base).apply(delete)
    domain.new_proposal(base).apply(delete, replay=True)  # a stored edit replays as it was accepted
    proposal = domain.new_proposal(base)
    cloud = ProjectCloud.load(project, LEVEL_ID, base)
    proposal.apply(EditOp("add_furniture", None, {"box": {"x": [0.9, 2.3], "y": [0.9, 1.9]}, "kind": "table"}), cloud=cloud)
    proposal.apply(delete)
    assert len(proposal.plan.furniture) == 1


def test_without_a_cloud_nothing_can_be_checked() -> None:
    proposal = _proposal(make_plan(), None)
    proposal.apply(EditOp("delete_furniture", "F001", {}))
    assert not proposal.plan.furniture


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
        assert error.value.key == KEY
    tree = scene.elements[TREE_1["id"]]
    ghost = tree.model_copy(update={"id": "ghost", "params": tree.params.model_copy(update={"trunk_xy": (20.0, 32.0)})})
    haunted = scene.model_copy(update={"elements": {**scene.elements, "ghost": ghost}})
    proposal = domain.new_proposal(haunted)
    proposal.apply(EditOp("delete_tree", "ghost", {}))
    assert "ghost" not in proposal.plan.elements
