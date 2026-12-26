# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Offline review policy and geometry evidence, without a model or a network."""

from types import SimpleNamespace

import numpy as np
import pytest

from assistant_synthetic import make_plan
from samcloud.assistant import prompts, review, score_guard
from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud
from samcloud.assistant.domains.outdoor_edits_ops import _fence_span_measured
from samcloud.assistant.edits import EditError, EditOp, Proposal
from samcloud.assistant.pointcloud import ProjectCloud
from samcloud.assistant.quality.model import Check
from samcloud.assistant.review_budget import adaptive_limits
from samcloud.assistant.review_checklist import completion_rows
from samcloud.assistant.scripts import plugins, tournament
from samcloud.assistant.scripts.config import ScriptSettings, load_script_settings
from samcloud.assistant.scripts.slots import PLUGIN, slots_for
from samcloud.assistant.settings import AssistantSettings


def card(**values):
    return SimpleNamespace(checks=[Check(key, key, key, 1.0, score, True, "measured") for key, score in values.items()])


@pytest.mark.parametrize("loss,drop,expected", [
    ("indoor.furniture_fit", 0.02, True),
    ("indoor.furniture_fit", 0.08, False),
    ("indoor.photo_depth", 0.02, False),
    ("indoor.rooms_enclosed", 0.02, False),
    ("indoor.wall_geometry", 0.02, False),
])
def test_small_losses_need_net_gain_without_hard_photo_or_headline_regression(loss, drop, expected):
    before = card(**{loss: 1, "indoor.wall_face_fit": 0.6})
    after = card(**{loss: 1 - drop, "indoor.wall_face_fit": 0.8})
    assert score_guard.net_gain(before, after, score_guard.regressions(before, after)) is expected
    if loss in score_guard.HARD_CHECKS | score_guard.PHOTO_CHECKS:
        assert not tournament.better_than(before, after, 0.05)


def test_missing_measurements_and_insufficient_weighted_gain_are_not_a_win():
    before = card(**{"outdoor.roof_fit": 0.3, "outdoor.facade_fit": 1})
    after = card(**{"outdoor.roof_fit": 0.5, "outdoor.facade_fit": 0.98})
    before.checks[0].score = float("nan")
    assert not score_guard.net_gain(before, after, score_guard.regressions(before, after))
    before.checks[0].score = 0.3
    after.checks[1].weight = 20
    assert not score_guard.net_gain(before, after, score_guard.regressions(before, after))
    after.checks[1].weight = 1
    before.checks.extend(card(**{"outdoor.roof_fit_strict": 0.1}).checks)
    assert not score_guard.net_gain(before, after, score_guard.regressions(before, after))
    assert not tournament.better_than(before, after, 0.05)


def test_budgets_grow_with_size_and_findings_and_respect_overrides():
    settings = AssistantSettings()
    base = adaptive_limits(settings, 10, 0)
    assert adaptive_limits(settings, 10**6, 500) == {
        "review_edit_reserve_calls": 32, "review_photo_reserve_calls": 24, "review_attempts_total": 80,
        "review_photo_phase_max_furniture": 16, "review_photo_phase_max_walls": 8,
        "review_photo_phase_max_outdoor": 12, "review_gate_trials": 16, "review_gate_repair_calls": 48,
    }
    for name, value in base.items():
        assert value < adaptive_limits(settings, 100, 0)[name] < 2 * value
        assert value < adaptive_limits(settings, 10, 1)[name] < 2 * value
        assert adaptive_limits(AssistantSettings(**{name: 0}), 1000, 12)[name] == 0
    assert review.tool_call_limit(2, defects=2) == review.tool_call_limit(2) + 8
    assert review.tool_call_limit(3, defects=1000) == review.tool_call_limit(3) + 32
    assert review.tool_call_limit(10000, defects=1000) == review.MAX_TOOL_CALLS
    assert review.time_limit(AssistantSettings(review_seconds_per_object=5), 10, defects=5)[0] == 1850
    assert review.time_limit(settings, 10, defects=3)[0] == 4140
    assert review.time_limit(settings, 10, defects=500)[0] == 7200
    assert review.time_limit(settings, 1879, defects=100)[0] == 86400  # above 500 objects the cap grows with the project, at most three times
    assert review.time_limit(AssistantSettings(review_timeout_s=23400), 1879, defects=100)[0] == 23400


def test_shipped_tournament_and_all_outdoor_slots_are_enabled_and_can_be_disabled(monkeypatch):
    monkeypatch.delenv(plugins.ENV_PLUGINS, raising=False)
    monkeypatch.delenv("SAMCLOUD_AI_SCRIPTS", raising=False)
    assert ScriptSettings().scripts_tournament and load_script_settings().scripts_tournament
    assert plugins.plugins_enabled()
    assert {s.name for s in slots_for("outdoor", PLUGIN)} >= {"facade_plane", "roof_faces", "pavement_boundary"}
    assert not plugins.plugins_enabled(ScriptSettings(scripts_enabled=False))
    monkeypatch.setenv(plugins.ENV_PLUGINS, "0")
    assert not plugins.plugins_enabled()


def test_long_wall_extension_checks_the_whole_span_and_replays_only_on_the_same_wall():
    plan = make_plan()
    plan.walls = plan.walls[:1]
    x = np.arange(8.005, 18, 0.01)
    xyz = np.column_stack((x, x * 0, x * 0 + 2.2))
    def cloud(points):
        return ProjectCloud(points, np.full(len(points), 2), units_per_metre=1, floor_z=0, ceiling_z=2.6)

    proposal = Proposal(plan)
    op = EditOp("extend_wall", "W001", {"end_m": 10})
    for missing in (None, cloud(xyz[(x < 12) | (x > 13)]), cloud(xyz - [0, 0, 1.5])):
        with pytest.raises(EditError):
            proposal.apply(op, cloud=missing)
    with pytest.raises(EditError):
        proposal.apply(EditOp("extend_wall", "W001", {"end_m": 17}), cloud=cloud(xyz))
    proposal.apply(op, cloud=cloud(xyz))
    assert proposal.plan.walls[0].centreline[-1][0] == pytest.approx(18)
    stored = proposal.ops[0]
    Proposal(plan).apply(stored, replay=True)
    with pytest.raises(EditError):
        Proposal(plan).apply(stored)
    plan.walls[0].centreline[-1][0] += 1
    with pytest.raises(EditError):
        Proposal(plan).apply(stored, replay=True)


def test_long_fence_bridge_requires_class_height_and_continuous_coverage():
    x = np.arange(0.01, 18, 0.04)
    xyz = np.column_stack((x, x * 0, x * 0 + 1.2))
    def check(points, code=77, length=10):
        return _fence_span_measured(OutdoorCloud(points, np.full(len(points), code)),
                                    np.array([0, 0, 1.2]), np.array([length, 0, 1.2]))

    assert check(xyz)
    assert not check(xyz, code=72)
    assert not check(xyz + [0, 0, 0.5])
    assert not check(xyz[(x < 3) | (x > 4)])
    assert not check(xyz, length=17)


def test_checklist_needs_a_measured_answer_photos_and_passing_final_checks():
    report = review.ReviewReport(kind="outdoor", photos_enabled=True, photos_used=2)
    claims = prompts.parse_review_checklist('REVIEW {"checklist":{"roofs":"fixed: cloud p90 8 cm","terrain":1}}')
    assert list(claims) == ["roofs"]
    after = card(**{"outdoor.roof_fit_strict": 1, "outdoor.roof_holes": 1, "outdoor.facade_fit": 1})
    assert completion_rows(report, after, claims)[0]["status"] == "open"
    after.checks[0].metrics = {"roofs": {"B1": {"p90_m": 0.08}}}
    rows = completion_rows(report, after, claims)
    assert rows[0]["status"] == "verified" and all(row["status"] == "open" for row in rows[1:])
    for attribute, value in (("passed", False), ("skipped", True)):
        setattr(after.checks[0], attribute, value)
        assert completion_rows(report, after, claims)[0]["status"] == "open"
        setattr(after.checks[0], attribute, not value)
    report.photos_used = 0
    assert completion_rows(report, after, claims)[0]["status"] == "open"
    for kind in ("indoor", "outdoor"):
        report.kind = kind
        prompt = prompts.review_final_prompt({}, kind=kind)
        assert "checklist" in prompt
        assert all(row["task"] in prompt and row["status"] == "open" for row in completion_rows(report, None, {}))


def test_measuring_a_door_alone_does_not_verify_window_heights():
    report = review.ReviewReport(kind="indoor", photos_enabled=True, photos_used=1)
    after = card(**{"indoor.opening_fit": 1, "indoor.windows_exterior": 1, "indoor.openings_in_walls": 1})
    for measured in (0, 1, 2):
        after.checks[0].metrics = {"windows": 2, "windows_measured": measured}
        row = completion_rows(report, after, {"windows": "ok: 2/2 checked"})[0]
        assert (row["status"] == "verified") == (measured == 2)


def test_marking_proof_uses_the_final_axis_and_classified_cloud():
    points = np.linspace(0, 3, 100)
    cloud = OutdoorCloud(np.column_stack((points, points * 0 + 0.04, points * 0)), np.full(len(points), 82))
    params = SimpleNamespace(closed=False, points=[[0, 0, 0], [3, 0, 0]])
    marking = SimpleNamespace(id="M1", kind="marking", params=params)
    scene = SimpleNamespace(settings=SimpleNamespace(origin_offset=None), elements={"M1": marking})
    domain = SimpleNamespace(load_base=lambda: scene, tool_context=lambda *a, **kw: SimpleNamespace(get_cloud=lambda: cloud))
    report = review.ReviewReport(kind="outdoor", photos_enabled=True, photos_used=2)

    def result():
        return next(row for row in completion_rows(report, card(), {"markings": "ok: 4 cm"}, domain)
                    if row["id"] == "markings")

    assert result()["status"] == "verified"
    assert result()["evidence"]["line:marking"]["worst_p90_m"] == 0.04
    params.points = [[0, 2, 0], [3, 2, 0]]
    assert result()["status"] == "open"
