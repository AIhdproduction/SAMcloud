# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A glass band through several storeys: the window of one storey confirms the candidate of the next, in any computing order."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from openings3d_synth import HEIGHT_M, make_plan
from samcloud.bim.openings3d.model import OpeningsResult, RefinedOpening, load_openings_3d, save_openings_3d
from samcloud.bim.openings3d.storeywindows import apply_storey_windows, candidate_entry, storey_windows_current
from samcloud.bim.plan_model import save_plan_model
from samcloud.dxf.state import DxfProjectState, save_state

STOREY_M = 2.9


def _window(x: float = 2.0, sill: float = 0.1, head: float = 2.4) -> RefinedOpening:
    return RefinedOpening("C001", "window", [x, 0.0], 1.0, 0.0, 0.25, "W001", sill, head, "points", evidence="points", confidence=0.5, line="W001", u0=x - 0.5, u1=x + 0.5)


def _directory(root: Path, index: int) -> Path:
    return root / "products" / "dxf" / f"level_{index}" / "ortho"


def _level(root: Path, index: int, windows: list[RefinedOpening], candidates: list[RefinedOpening]) -> None:
    plan = make_plan(4.0)
    plan.level_id, plan.floor_z, plan.ceiling_z = f"level_{index}", index * STOREY_M, index * STOREY_M + HEIGHT_M
    save_plan_model(plan, _directory(root, index))
    save_openings_3d(OpeningsResult(windows, unconfirmed=[candidate_entry(item) for item in candidates]), _directory(root, index))


def _windows(root: Path, index: int) -> int:
    return sum(item.kind == "window" for item in load_openings_3d(_directory(root, index)).openings)


@pytest.mark.parametrize("own", [1, 2, 3])
def test_one_storey_with_its_own_evidence_confirms_the_whole_band(tmp_path: Path, own: int) -> None:
    for index in (1, 2, 3):
        _level(tmp_path, index, [_window()] if index == own else [], [] if index == own else [_window(2.05)])
    for index in (1, 2, 3):
        assert storey_windows_current(tmp_path, f"level_{index}") is (index == own)
        assert apply_storey_windows(tmp_path, f"level_{index}") == (index != own)
        assert _windows(tmp_path, index) == 1 and storey_windows_current(tmp_path, f"level_{index}")
    before = _directory(tmp_path, 3).joinpath("openings_3d.json").read_bytes()
    apply_storey_windows(tmp_path, "level_3")
    assert _directory(tmp_path, 3).joinpath("openings_3d.json").read_bytes() == before  # idempotent
    _level(tmp_path, own, [], [])  # the evidence is gone: the candidates never confirm each other
    for index in {1, 2, 3} - {own}:
        assert not storey_windows_current(tmp_path, f"level_{index}")
        assert apply_storey_windows(tmp_path, f"level_{index}") == 0 and _windows(tmp_path, index) == 0


@pytest.mark.parametrize("neighbour", [None, _window(3.4), _window(head=2.0)], ids=["none", "beside it", "ends below the ceiling"])
def test_a_candidate_without_a_continuing_window_stays_unconfirmed(tmp_path: Path, neighbour: RefinedOpening | None) -> None:
    _level(tmp_path, 1, [neighbour] if neighbour else [], [])
    _level(tmp_path, 2, [], [_window()])
    assert storey_windows_current(tmp_path, "level_2") and apply_storey_windows(tmp_path, "level_2") == 0
    assert _windows(tmp_path, 2) == 0


def test_the_same_glass_on_two_wall_lines_gives_one_window(tmp_path: Path) -> None:
    """Doubled wall lines 2 cm apart each carry a candidate: the more confident one becomes the window, the other none on top of it."""
    twin = replace(_window(), line="W002", host_wall_id="W002", center=[2.0, 0.02], confidence=0.6)
    _level(tmp_path, 1, [_window()], [])
    _level(tmp_path, 2, [], [_window(), twin])
    assert apply_storey_windows(tmp_path, "level_2") == 1 and storey_windows_current(tmp_path, "level_2")
    window, = load_openings_3d(_directory(tmp_path, 2)).openings
    assert window.line == "W002"


def test_a_candidate_reaching_into_a_door_of_the_level_is_no_window(tmp_path: Path) -> None:
    door = replace(_window(2.9), kind="door", sill_m=0.0, head_m=2.0)  # overlaps the glass by 0.1 m only: no duplicate
    _level(tmp_path, 1, [_window()], [])
    _level(tmp_path, 2, [door], [_window()])
    assert apply_storey_windows(tmp_path, "level_2") == 0


def test_openings_left_over_from_a_replaced_storey_confirm_nothing(tmp_path: Path) -> None:
    _level(tmp_path, 1, [], [_window()])
    _level(tmp_path, 2, [_window()], [])
    save_state(tmp_path, DxfProjectState(levels=[{"id": "level_1", "name": "1", "floor_z": STOREY_M, "ceiling_z": None, "checked": True}]))
    assert storey_windows_current(tmp_path, "level_1") and apply_storey_windows(tmp_path, "level_1") == 0
