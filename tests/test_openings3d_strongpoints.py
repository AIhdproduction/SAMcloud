# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Full mode: an unknown photograph vote is no counter-evidence against a strongly evidenced point-cloud window."""

from __future__ import annotations

import numpy as np
import pytest

from openings3d_synth import CELL, Scene, build_evidence, make_plan
from samcloud.bim.openings3d.detect import Detection
from samcloud.bim.openings3d.strongpoints import promote_strong_windows, strong_window_evidence
from samcloud.bim.plan_model import PlanOpening

HOLE = (1.0, 2.6, 0.9, 2.1)


def _glazed(window_density: float, door_density: float = 0.0, plan_openings=None, kind: str = "exterior"):
    """A hole in the wall points filled with window-class (and optionally door-class) points; no photograph vote at all."""
    plan = make_plan(4.0, kind=kind, openings=plan_openings)
    evidence, plan, config = build_evidence(Scene(holes=[HOLE]), plan=plan)
    rng = np.random.default_rng(5)
    rows = slice(int(HOLE[2] / CELL), int(HOLE[3] / CELL))
    cols = slice(int(HOLE[0] / CELL), int(HOLE[1] / CELL))
    for name, density in (("win", window_density), ("door", door_density)):
        evidence.grids[name][rows, cols] = rng.poisson(density, evidence.grids[name][rows, cols].shape)
    return evidence, plan, config


def test_dense_window_points_keep_the_window_without_a_photograph_vote() -> None:
    evidence, plan, config = _glazed(10.0)
    detection = Detection([], [], [])  # the photograph detection emitted nothing: the vote is unknown
    assert promote_strong_windows({evidence.line.id: evidence}, detection, plan, config) == 1
    window, = detection.openings
    assert window.kind == "window" and window.height_source == "points"
    assert window.width_m == pytest.approx(1.6, abs=0.15)
    assert window.sill_m == pytest.approx(0.9, abs=0.15) and window.head_m == pytest.approx(2.1, abs=0.15)
    assert "photograph vote unknown" in window.evidence


def test_weak_window_points_or_door_dominance_still_drop_the_window() -> None:
    for window_density, door_density in ((1.0, 0.0), (10.0, 6.0)):  # sparse glass / door evidence outweighs a third of the glass
        evidence, plan, config = _glazed(window_density, door_density)
        detection = Detection([], [], [])
        promote_strong_windows({evidence.line.id: evidence}, detection, plan, config)
        assert [o for o in detection.openings if o.kind == "window"] == []


def test_a_window_the_photographs_emitted_is_not_added_twice() -> None:
    evidence, plan, config = _glazed(10.0)
    detection = Detection([], [], [])
    promote_strong_windows({evidence.line.id: evidence}, detection, plan, config)
    assert promote_strong_windows({evidence.line.id: evidence}, detection, plan, config) == 0
    assert len(detection.openings) == 1


def test_plan_window_on_dense_glazing_is_kept_with_its_own_span(monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.bim.openings3d import strongpoints

    seed = PlanOpening("O001", "window", [1.4, 0.0], 0.8, 0.0, 0.25, "W001")  # narrower than the glazed hole: the plan span stays
    evidence, plan, config = _glazed(10.0, plan_openings=[seed])
    monkeypatch.setattr(strongpoints, "detect_point_openings", lambda *_: [])  # the point detection found no hole of its own
    detection = Detection([], [], [])
    assert promote_strong_windows({evidence.line.id: evidence}, detection, plan, config) == 1
    window, = detection.openings
    assert window.center[0] == pytest.approx(1.4, abs=0.1) and window.width_m == pytest.approx(0.8, abs=0.1)
    assert window.sill_m == pytest.approx(0.9, abs=0.15) and "plan window" in window.evidence


def test_plan_window_without_window_points_is_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.bim.openings3d import strongpoints

    seed = PlanOpening("O001", "window", [1.4, 0.0], 0.8, 0.0, 0.25, "W001")
    evidence, plan, config = _glazed(0.0, plan_openings=[seed])
    monkeypatch.setattr(strongpoints, "detect_point_openings", lambda *_: [])
    detection = Detection([], [], [])
    assert promote_strong_windows({evidence.line.id: evidence}, detection, plan, config) == 0


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({"win": 5000, "door": 0, "wall": 0, "other": 0}, True),
        ({"win": 900, "door": 0, "wall": 0, "other": 0}, False),  # too few points
        ({"win": 5000, "door": 2000, "wall": 0, "other": 0}, False),  # door-class dominates
        ({"win": 5000, "door": 0, "wall": 20000, "other": 0}, False),  # the wall is visible behind the glass
    ],
)
def test_strong_window_evidence_rule(counts: dict[str, int], expected: bool) -> None:
    from samcloud.bim.openings3d.config import load_openings_config

    assert strong_window_evidence(counts, 500.0, load_openings_config()) is expected


def _with_rooms(kind: str, both_sides: bool):
    from dataclasses import replace

    from samcloud.bim.plan_model import PlanRoom

    def room(identifier: str, y0: float, y1: float) -> PlanRoom:
        ring = [[-1.0, y0], [5.0, y0], [5.0, y1], [-1.0, y1]]
        return PlanRoom(identifier, identifier, {"exterior": ring, "holes": []}, 6.0 * (y1 - y0), [2.0, (y0 + y1) / 2])

    plan = make_plan(4.0, kind=kind)
    evidence, plan, config = build_evidence(Scene(holes=[HOLE]), plan=plan)
    rng = np.random.default_rng(5)
    rows, cols = slice(int(HOLE[2] / CELL), int(HOLE[3] / CELL)), slice(int(HOLE[0] / CELL), int(HOLE[1] / CELL))
    evidence.grids["win"][rows, cols] = rng.poisson(10.0, evidence.grids["win"][rows, cols].shape)
    rooms = [room("R1", 0.3, 3.0), *([room("R2", -3.0, -0.3)] if both_sides else [])]
    return evidence, replace(plan, rooms=rooms), config


@pytest.mark.parametrize(("kind", "both_sides", "kept"), [("exterior", False, 1), ("exterior", True, 0), ("interior", False, 0)])
def test_glass_of_an_interior_wall_needs_the_photographs(kind: str, both_sides: bool, kept: int) -> None:
    evidence, plan, config = _with_rooms(kind, both_sides)
    detection = Detection([], [], [])
    assert promote_strong_windows({evidence.line.id: evidence}, detection, plan, config) == kept


def test_a_window_displaced_by_a_door_candidate_that_is_no_opening_comes_back() -> None:
    """A plan gap at a floor-to-ceiling window becomes a confident door candidate; once it is measured as no opening the window counts."""
    from samcloud.bim.openings3d.classify import restore_windows
    from samcloud.bim.openings3d.model import RefinedOpening

    evidence, plan, config = _glazed(10.0)
    door = RefinedOpening("C001", "door", [1.8, 0.0], 1.0, 0.0, 0.25, "W001", 0.0, 2.1, "default", confidence=0.99, line=evidence.line.id, u0=1.3, u1=2.3)
    detection = Detection([door], [], [])
    promote_strong_windows({evidence.line.id: evidence}, detection, plan, config)
    assert [item.kind for item in detection.openings] == ["door"]  # the candidate wins before it is measured
    assert restore_windows([door], detection.duplicates, plan, config) == []  # a real door: the window stays out
    window, = restore_windows([], detection.duplicates, plan, config)
    assert window.kind == "window" and window.width_m == pytest.approx(1.6, abs=0.15)


@pytest.mark.parametrize("kind", ["interior", "partition"])
def test_strong_glass_on_a_wall_not_called_exterior_is_only_a_storey_candidate(kind: str) -> None:
    evidence, plan, config = _glazed(10.0, kind=kind)
    detection = Detection([], [], [])
    assert promote_strong_windows({evidence.line.id: evidence}, detection, plan, config) == 0
    assert detection.openings == [] and [item.kind for item in detection.storey_candidates] == ["window"]
