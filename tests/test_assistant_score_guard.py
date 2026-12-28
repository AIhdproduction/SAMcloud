# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Score guard + room name policy of the automatic AI review (samcloud.assistant.score_guard, the room name rule of
samcloud.assistant.edits): an edit without German + English room names is refused with a reason the model can act on;
a turn that lowers a quality check is taken back (the ops that touched the blamed elements) or becomes the first task of
the next turn; open regressions are taken back at the end and the end score never falls below the start; the switch
off restores the old behaviour.  Fake providers and fake quality packages only, no network, temp folders only."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_plan, make_project
from samcloud.assistant import review, review_learning, score_guard
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import EditError, EditOp, Proposal, check_room_name_policy, find_element, generic_room_name
from samcloud.assistant.history import History
from samcloud.assistant.knowledge import paths
from samcloud.assistant.quality.model import Check, Scorecard, weighted_score
from test_assistant_agent import FakeProvider, call, calls, say

CREDS = {"openai_api_key": "sk-test-DUMMY-0000", "openrouter_api_key": "sk-or-test-DUMMY", "anthropic_api_key": "sk-ant-test-DUMMY"}


@pytest.fixture(autouse=True)
def _private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.setenv(paths.ENV_BASELINE_DIR, str(tmp_path / "base"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    monkeypatch.setenv("SAMCLOUD_AI_SCRIPTS", "0")
    return tmp_path


# ------------------------------------------------------------------------------------------- room name policy

def _apply(plan: Any, op: str, target: str | None, **params: Any) -> Proposal:
    proposal = Proposal(plan)
    proposal.apply(EditOp(op, target, params))
    return proposal


@pytest.mark.parametrize(("op", "target", "params"), [
    ("rename_room", "R001", {"name_de": "Ankleide"}),                    # no English name, unknown to the label tables
    ("rename_room", "R001", {"name": "Ankleide", "name_en": ""}),         # blank English name
    ("rename_room", "R001", {"name_en": "Kitchen"}),                     # no German name
    ("rename_room", "R001", {"name_de": "Raum", "name_en": "Room"}),     # placeholders remove the real label
    ("rename_room", "R001", {"name_de": "R001", "name_en": "Kitchen"}),  # the id is no name
    ("rename_room", "R001", {"name_de": " ", "name_en": " "}),           # empties the label
    ("rename_rooms_bulk", None, {"names": [{"id": "R001", "name_de": "Bad", "name_en": "Bathroom"},
                                           {"id": "R002", "name": "Kinderzimmer"}]}),
    ("rename_rooms_bulk", None, {"names": {"R001": "Ankleide"}}),
    ("rename_room", "R001", {"name_de": "Küche", "name_en": "Room 2"}),  # placeholder English name
    ("add_room", None, {"outline": [[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]], "name_de": "Ankleide", "name_en": ""}),
    ("split_room", "R001", {"line": [[0.0, 2.5], [4.0, 2.5]]}),
    ("split_room", "R001", {"line": [[0.0, 2.5], [4.0, 2.5]], "name": "Ankleide"}),
    ("merge_rooms", "R001", {"rooms": ["R002"], "name": "Ankleide"}),
])
def test_room_edits_without_german_and_english_names_are_refused_with_a_reason(op: str, target: str | None,
                                                                              params: dict[str, Any]) -> None:
    with pytest.raises(EditError) as error:
        check_room_name_policy(EditOp(op, target, params))
    message = error.value.message
    assert "name_de" in message and "name_en" in message and "send the edit again" in message
    assert error.value.key == "assistant.edit.bad_params"


@pytest.mark.parametrize("ops", [
    [("rename_room", "R001", {"name_de": "Ankleide"})],
    [("rename_room", "R001", {"name_de": "Raum", "name_en": "Room"})],
    [("rename_room", "R001", {"name_de": "", "name_en": "Kitchen"})],  # the op's own check refuses an empty German name
    [("split_room", "R001", {"line": [[0.0, 2.5], [4.0, 2.5]]})],
    [("delete_wall", "W005", {}), ("merge_rooms", "R001", {"rooms": ["R002"], "name": "Ankleide"})],
])
def test_a_refused_room_edit_changes_nothing(ops: list[tuple[str, str, dict[str, Any]]]) -> None:
    plan = make_plan()
    proposal = Proposal(plan)
    with pytest.raises(EditError):
        for op, target, params in ops:
            proposal.apply(EditOp(op, target, params))
    assert [(room.id, room.name) for room in proposal.plan.rooms if room.id in ("R001", "R002")][0] == ("R001", "Wohnen")
    assert [room.name for room in plan.rooms] == ["Wohnen", "Schlafen"]


def test_room_edits_with_both_names_apply_and_stored_edits_still_replay() -> None:
    renamed = _apply(make_plan(), "rename_room", "R001", name_de="Küche", name_en="Kitchen")
    room = find_element(renamed.plan, "R001")[1]
    assert (room.name, room.name_en) == ("Küche", "Kitchen")
    bulk = _apply(make_plan(), "rename_rooms_bulk", None, names=[{"id": "R001", "name_de": "Bad", "name_en": "Bathroom"},
                                                                 {"id": "R002", "name": "Küche", "name_en": "Kitchen"}])
    assert [(r.name, r.name_en) for r in bulk.plan.rooms] == [("Bad", "Bathroom"), ("Küche", "Kitchen")]
    split = _apply(make_plan(), "split_room", "R001", line=[[0.0, 2.5], [4.0, 2.5]], name_de="Bad", name_en="Bathroom")
    new = [r for r in split.plan.rooms if r.id not in ("R001", "R002")]
    assert len(new) == 1 and (new[0].name, new[0].name_en) == ("Bad", "Bathroom")
    # a German name the DXF label tables translate is enough (the label reads "Kitchen" in English, as the score checks)
    known = find_element(_apply(make_plan(), "rename_room", "R001", name="Küche").plan, "R001")[1]
    assert known.name == "Küche" and known.name_en is None
    # an edit stored before the rule (German name only) keeps replaying from the history
    old = Proposal(make_plan())
    old.apply(EditOp("rename_room", "R001", {"name": "Ankleide"}), replay=True)
    assert find_element(old.plan, "R001")[1].name == "Ankleide"
    assert generic_room_name("Raum 3") and generic_room_name("room") and generic_room_name("R004", "R004")
    assert not generic_room_name("Schlafzimmer") and not generic_room_name("WC")


def _settings(**overrides: Any) -> ai_settings.AssistantSettings:
    values: dict[str, Any] = {"enabled": True, "auto_review": True, "provider": "openai", "model": "fake-model",
                              "cost_limit_request_usd": 0.0, "cost_limit_project_day_usd": 0.0, "review_batch_size": 6,
                              **overrides}
    return ai_settings.AssistantSettings(**values)


def _run(project: Path, logs: list[str] | None = None, **settings: Any) -> review.ReviewReport:
    sink = logs if logs is not None else []
    return review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(**settings), creds=CREDS,
                             logger=sink.append)


def verdict(*ids: str) -> Any:
    return say("Done.\nREVIEW " + json.dumps({"elements": [{"id": i, "verdict": "fixed", "reason": "x"} for i in ids],
                                              "suggestions": []}))


def _tool_replies(provider: FakeProvider) -> list[str]:
    return [message.content for request in provider.requests for message in request if message.role == "tool"]


def test_the_model_gets_the_reason_back_and_can_send_the_rename_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    provider = FakeProvider([call("rename_room", target="R001", name_de="Ankleide", reason="wardrobe walls"),
                             call("rename_room", target="R001", name_de="Ankleide", name_en="Dressing room", reason="wardrobe walls"),
                             verdict("R001"), verdict(), verdict(), verdict(), verdict()])
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review_learning, "_quality", lambda: None)

    report = _run(project)

    first = json.loads(_tool_replies(provider)[0])
    assert "name_en" in first["error"] and "send the edit again" in first["error"]
    room = find_element(IndoorDomain(project, LEVEL_ID).load_base(), "R001")[1]
    assert (room.name, room.name_en) == ("Ankleide", "Dressing room") and report.applied_edits >= 1


# ---------------------------------------------------------------------------------------------- score guard

def _thickness(plan: Any, wall_id: str) -> float:
    return round(float(find_element(plan, wall_id)[1].thickness_m), 3)


class PlanQuality:
    """A quality package whose checks follow the plan (wall thicknesses of the synthetic two-room storey):

    * wall_geometry 0.5 when W005 is thinner than 0.18 m (blames W005: a regression this turn caused itself);
    * walls_to_ceiling 0.8 -> 1.0 when W001 is thinner than 0.28 m (the improvement of the same turn);
    * rooms_enclosed 0.6 when W002 is not 0.30 m, blaming O001 (an element the W002 edit does not touch);
    * extent / outline_clean / floor_closed lose 0.004 each when W003 is not 0.30 m (below the per-check threshold);
    * dxf_labels (an export file check) drops whenever W001 changed (must not count)."""

    def __init__(self) -> None:
        self.calls = 0

    def compute_scorecard(self, project_dir: Path, scope: str, *, kind: str, plan: Any = None) -> Scorecard:
        self.calls += 1
        w1, w2, w3, w5 = (_thickness(plan, wall) for wall in ("W001", "W002", "W003", "W005"))

        def check(check_id: str, score: float, ids: list[str] | None = None) -> Check:
            return Check(id=check_id, title_de=check_id, title_en=check_id.split(".")[1], weight=1.0, score=score,
                         passed=score >= 0.999, details=f"{check_id} details", element_ids=list(ids or []))

        drift = 0.996 if abs(w3 - 0.30) > 1e-6 else 1.0
        checks = [
            check("indoor.wall_geometry", 0.5 if w5 < 0.18 else 1.0, ["W005"] if w5 < 0.18 else []),
            check("indoor.walls_to_ceiling", 1.0 if w1 < 0.28 else 0.8, [] if w1 < 0.28 else ["W001"]),
            check("indoor.rooms_enclosed", 0.6 if abs(w2 - 0.30) > 1e-6 else 1.0, ["O001"] if abs(w2 - 0.30) > 1e-6 else []),
            check("indoor.extent", drift), check("indoor.outline_clean", drift), check("indoor.floor_closed", drift),
            check("indoor.dxf_labels", 0.5 if w1 < 0.28 else 1.0, ["R001"] if w1 < 0.28 else []),
        ]
        return Scorecard(kind=kind, scope=scope, score=weighted_score(checks), checks=checks, seconds=0.01)

    def goal_spec(self, kind: str) -> str:
        return "- indoor.wall_geometry: walls are straight and plausibly thick"

    def record_scorecards(self, *args: Any, **kwargs: Any) -> dict:
        return {}


def _use(monkeypatch: pytest.MonkeyPatch, provider: Any, quality: Any) -> Any:
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    monkeypatch.setattr(review_learning, "_quality", lambda: quality)
    return provider


def _plan(project: Path) -> Any:
    return IndoorDomain(project, LEVEL_ID).load_base()


def _trade_cards(gain="indoor.wall_face_fit", metrics=None):
    cards = []
    for fit, other in ((0.6, 1.0), (0.8, 0.98)):
        checks = [
            Check(gain, "fit", "fit", 1.0, fit, False, "measured", metrics=metrics or {}),
            Check("indoor.furniture_fit", "other", "other", 1.0, other, False, "measured"),
        ]
        cards.append(Scorecard("indoor", LEVEL_ID, weighted_score(checks), checks, 0.01))
    return cards


@pytest.mark.parametrize("operation,target", [("delete_wall", "W002"), ("delete_wall", "W005"),
                                               ("delete_opening", "O001")])
def test_net_gain_cannot_buy_a_missing_wall_or_door(operation, target):
    plan = make_plan()
    edited = _apply(plan, operation, target).plan
    assert find_element(edited, target) is None
    before, after = _trade_cards()
    losses = score_guard.regressions(before, after)
    for group in (None, "realism"):
        start, end = score_guard.paired_scores(before, after, group)
        assert end > start
    assert score_guard.net_gain(before, after, losses, before_model=plan, after_model=plan)
    assert not score_guard.net_gain(before, after, losses, before_model=plan, after_model=edited)


@pytest.mark.parametrize("gain", ["indoor.photo_silhouette", "indoor.photo_edges", "indoor.photo_depth"])
def test_net_gain_requires_sharp_photos_on_both_sides(gain):
    before, after = _trade_cards(gain)
    losses = score_guard.regressions(before, after)
    assert not score_guard.net_gain(before, after, losses)
    for card in (before, after):
        card.checks[0].metrics["sharp_views_digest"] = "same sharp views"
    assert score_guard.net_gain(before, after, losses)
    after.checks[0].metrics["sharp_views_digest"] = ""
    assert not score_guard.net_gain(before, after, losses)


def test_blurry_view_cannot_supply_sam_or_photo_gain():
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from samcloud.assistant.quality.realism_checks import check_photo_silhouette
    from samcloud.assistant.visual.realism import RealismState, result_from_dict
    from test_visual_realism import _ring, _room, _truth_raster

    geometry = _room()
    views = _ring(3)
    rasters = {}
    for index, view in enumerate(views):
        truth = _truth_raster(geometry, view)
        gray = truth.edge_mask.astype(np.uint8) * 255
        rasters[view.name] = SimpleNamespace(gray=cv2.GaussianBlur(gray, (31, 31), 7) if index == 0 else gray,
                                            edge_mask=truth.edge_mask, edge_orientation=truth.orientation,
                                            depth=truth.depth, labels=truth.labels)
    blurry = RealismState(geometry, views[:1], kind="indoor", rasters=rasters).full()
    assert blurry.views == 0 and not blurry.sharp_views_digest
    assert blurry.silhouette_score is blurry.edge_score is blurry.depth_score is None
    mixed = RealismState(geometry, views, kind="indoor", rasters=rasters).full()
    sharp = RealismState(geometry, views[1:], kind="indoor", rasters=rasters).full()
    assert mixed.views == mixed.labelled_views == 2
    assert mixed.check_scores() == sharp.check_scores()
    restored = result_from_dict(mixed.to_dict())
    check = check_photo_silhouette(SimpleNamespace(plan=None, _photo_realism=restored))
    assert check.metrics["sharp_views_digest"] == sharp.sharp_views_digest != ""


def test_net_gain_does_not_keep_a_stored_door_deletion(tmp_path, monkeypatch):
    class DoorQuality(PlanQuality):
        def compute_scorecard(self, project_dir, scope, *, kind, plan=None):
            missing = find_element(plan, "O001") is None
            card = _trade_cards()[int(missing)]
            if missing:
                card.checks[1].element_ids = ["O001"]
            return card

    from samcloud.assistant.domains.indoor import IndoorDomain

    monkeypatch.setattr("samcloud.assistant.visible_guard.check_indoor", lambda *_a, **_k: set())  # this test is about the score, not the scan points
    project = make_project(tmp_path, with_cloud=True)
    _use(monkeypatch, FakeProvider([call("delete_opening", target="O001", reason="suspected duplicate door"),
                                   verdict("O001"), verdict(), verdict(), verdict()]), DoorQuality())
    logs = []
    _run(project, logs)
    assert any("took back" in line and "indoor.furniture_fit" in line for line in logs)
    assert find_element(_plan(project), "O001") is not None
    assert not _active_ops(project)


def test_net_gain_keeps_both_stored_ops_after_the_final_gate(tmp_path, monkeypatch):
    class FitQuality(PlanQuality):
        def compute_scorecard(self, project_dir, scope, *, kind, plan=None):
            changed = _thickness(plan, "W005") < 0.18
            checks = [
                Check("indoor.wall_face_fit", "wall", "wall", 1.0,
                      0.8 if _thickness(plan, "W001") < 0.28 else 0.6, False, "wall points"),
                Check("indoor.furniture_fit", "fit", "fit", 1.0, 0.98 if changed else 1.0,
                      not changed, "footprint", element_ids=["W005"] if changed else []),
            ]
            return Scorecard(kind=kind, scope=scope, score=weighted_score(checks), checks=checks, seconds=0.01)

    project = make_project(tmp_path, with_cloud=True)
    _use(monkeypatch, FakeProvider([TWO_WALLS, verdict("W005", "W001"), verdict(), verdict(), verdict()]), FitQuality())
    logs = []
    report = _run(project, logs)
    assert report.applied_ops == 2
    assert any("measured net gain" in line for line in logs)
    assert _active_ops(project) == [[("set_wall_thickness", "W005"), ("set_wall_thickness", "W001")]]
    _end_not_below_start(logs)


def _end_not_below_start(logs: list[str]) -> None:
    import re

    line = next(line for line in logs if "score guard: end " in line)
    # the end line compares like with like (checks judged at the start AND at the end, the end gate's numbers)
    start, end = (float(value) for value in re.search(r"start ([\d.]+) -> end ([\d.]+) \(shared checks: \d+\)", line).groups())
    assert end >= start - 0.01, line


def _active_ops(project: Path) -> list[list[tuple[str, str]]]:
    history = History.load(project, LEVEL_ID)
    return [[(op["op"], op.get("target")) for op in edit["ops"]] for edit in history.active_edits()]


TWO_WALLS = calls(("set_wall_thickness", {"target": "W005", "thickness_m": 0.15, "chain": False, "reason": "measured"}),
                  ("set_wall_thickness", {"target": "W001", "thickness_m": 0.25, "chain": False, "reason": "measured"}))


@pytest.mark.parametrize("provider_name", ["openai", "openrouter", "anthropic"])
def test_a_turn_that_lowers_a_check_loses_exactly_the_ops_that_caused_it(provider_name: str, tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    provider = _use(monkeypatch, FakeProvider([TWO_WALLS, verdict("W005", "W001"), verdict(), verdict(), verdict(),
                                               verdict()]), PlanQuality())
    logs: list[str] = []

    report = _run(project, logs, provider=provider_name)

    plan = _plan(project)
    assert _thickness(plan, "W005") == 0.20  # the op that broke indoor.wall_geometry was taken back
    assert _thickness(plan, "W001") == 0.25  # the improving op of the same turn stays (dxf_labels is not judged)
    assert _active_ops(project) == [[("set_wall_thickness", "W001")]]
    assert report.edit_ids == [History.load(project, LEVEL_ID).active_edits()[0]["id"]]
    text = "\n".join(logs)
    assert "score guard: turn 1: took back 1 of 2 edit operations (they changed W005)" in text
    assert "indoor.wall_geometry (wall_geometry) fell from 1.00 to 0.50 in turn 1" in text
    assert any(note.startswith("score guard:") for note in report.notes)
    entry = next(item for item in report.elements if item["id"] == "W005")
    assert entry["action"] == "checked" and entry["reason"].startswith("score guard: change taken back")
    _end_not_below_start(logs)
    # the official score still holds the DXF label check, which reads the export made before the review (W001 "lost" its
    # label there); the export after the review rebuilds it, so the guard does not judge that check
    assert report.score_after < report.score_before
    assert provider.requests  # the same guard for every provider: nothing provider-specific above


def test_a_regression_the_turn_did_not_cause_itself_becomes_the_first_task_and_is_taken_back_at_the_end(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    first = call("set_wall_thickness", target="W002", thickness_m=0.25, chain=False, reason="measured")
    provider = _use(monkeypatch, FakeProvider([first, verdict("W002"), verdict(), verdict(), verdict(), verdict()]),
                    PlanQuality())
    logs: list[str] = []

    report = _run(project, logs)

    batch_prompts = [request[-1].content for request in provider.requests if "SCORE GUARD - fix this first" in request[-1].content]
    assert batch_prompts and "indoor.rooms_enclosed" in batch_prompts[0] and "O001" in batch_prompts[0]
    # the last request is the gate repair turn (no answer = the take-back stands); the final turn comes before it
    gate = provider.requests[-1][-1].content
    assert gate.startswith("END GATE 1/") and "G1 indoor.rooms_enclosed 1.00 -> 0.60" in gate and "O001" in gate
    final = next(request[-1].content for request in reversed(provider.requests)
                 if not request[-1].content.startswith("END GATE"))
    assert "REGRESSION in this review" in final and "indoor.rooms_enclosed" in final
    rows = {row["check"]: row for row in report.gate_repair["findings"]}
    assert report.gate_repair["rounds"] == 1 and rows["indoor.rooms_enclosed"]["outcome"] == "undone"
    assert rows["indoor.rooms_enclosed"]["answer"] == "none" and report.gate_repair["fixed"] == 0
    assert report.end_gate_undone and report.end_gate_undone[0]["reason"] == "end gate: indoor.rooms_enclosed 1.00 -> 0.60"
    text = "\n".join(logs)
    assert "not an element this turn changed, so it is the first task of the next turn" in text
    assert "turn 1 taken back at the end (open regression" in text
    assert _thickness(_plan(project), "W002") == 0.30 and _active_ops(project) == []
    assert report.applied_edits == 0 and report.score_after >= report.score_before


def test_a_regression_the_model_fixes_in_the_next_turn_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    first = call("set_wall_thickness", target="W002", thickness_m=0.25, chain=False, reason="measured")
    fix = call("set_wall_thickness", target="W002", thickness_m=0.30, chain=False, reason="score guard task")
    _use(monkeypatch, FakeProvider([first, verdict("W002"), fix, verdict("W002"), verdict(), verdict(), verdict()]),
         PlanQuality())
    logs: list[str] = []

    report = _run(project, logs)

    text = "\n".join(logs)
    assert "indoor.rooms_enclosed is back at 1.00 (the AI fixed the regression of turn 1)" in text
    assert "taken back at the end" not in text
    assert len(_active_ops(project)) == 2 and _thickness(_plan(project), "W002") == 0.30
    assert report.score_after >= report.score_before


def test_the_end_score_never_falls_below_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    drift = call("set_wall_thickness", target="W003", thickness_m=0.25, chain=False, reason="measured")
    _use(monkeypatch, FakeProvider([drift, verdict("W003"), verdict(), verdict(), verdict(), verdict()]), PlanQuality())
    logs: list[str] = []

    report = _run(project, logs)

    text = "\n".join(logs)
    assert "fell from" not in text  # each check lost only 0.004: no single regression ...
    assert "turn 1 taken back at the end (end score" in text  # ... but the total did, so the turn is taken back
    assert _thickness(_plan(project), "W003") == 0.30
    assert report.score_after >= report.score_before


def test_switched_off_the_review_behaves_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = make_project(tmp_path, with_cloud=True)
    quality = PlanQuality()
    _use(monkeypatch, FakeProvider([TWO_WALLS, verdict("W005", "W001"), verdict(), verdict(), verdict(), verdict()]), quality)
    logs: list[str] = []

    report = _run(project, logs, score_guard=False)

    plan = _plan(project)
    assert _thickness(plan, "W005") == 0.15 and _thickness(plan, "W001") == 0.25
    assert not any("score guard" in line for line in logs) and not any("score guard" in note for note in report.notes)
    assert quality.calls == 3  # before, the final turn, after: no scorecard per turn
    assert report.score_after < report.score_before  # the old behaviour: nothing stops the drop


def test_the_switch_is_in_the_shipped_config_and_the_settings_mirror() -> None:
    assert ai_settings.AssistantSettings().score_guard is True
    assert ai_settings.load_settings().score_guard is True
    data = ai_settings.secretfile.read_yaml(ai_settings.DEFAULTS_PATH)
    assert data["score_guard"] is True


# -------------------------------------------------------------------------------------------------- outdoor

def test_outdoor_a_deletion_that_lowers_a_check_is_taken_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from assistant_outdoor_synthetic import copy_project
    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.domains.outdoor_edits import kind_of

    monkeypatch.setattr("samcloud.assistant.visible_guard.check_outdoor", lambda *_a: set())  # the synthetic scan shows this fence
    project = copy_project(tmp_path / "site")
    fence = next(e.id for e in OutdoorDomain(project, "site", mode="outdoor").load_base().elements.values()
                 if kind_of(e) == "fence")
    empty = say('REVIEW {"elements": [], "suggestions": []}')

    class Scripted(FakeProvider):
        def __init__(self) -> None:
            super().__init__([])
            self.done = False

        def chat(self, messages: Any, tools: Any, **kwargs: Any) -> Any:
            prompt = next(m.content for m in reversed(messages) if m.role == "user")
            if not self.done and f'"{fence}"' in prompt and "Review batch" in prompt:
                self.done = True
                self.script = [call("delete_fence", target=fence, reason="looks like a phantom"),
                               say('REVIEW {"elements": [{"id": "%s", "verdict": "deleted", "reason": ""}]}' % fence)]
            elif not self.script:
                self.script = [empty]
            return super().chat(messages, tools, **kwargs)

    class SiteQuality(PlanQuality):
        def compute_scorecard(self, project_dir: Path, scope: str, *, kind: str, plan: Any = None) -> Scorecard:
            self.calls += 1
            present = fence in plan.elements
            checks = [Check(id="outdoor.no_phantoms", title_de="x", title_en="No phantom objects", weight=1.5,
                            score=1.0 if present else 0.5, passed=present, details="the fence is real (points + photos)",
                            element_ids=[] if present else [fence]),
                      Check(id="outdoor.labels", title_de="x", title_en="Labels", weight=2.0, score=0.3, passed=False,
                            details="read from the DXF", element_ids=[])]
            return Scorecard(kind=kind, scope=scope, score=weighted_score(checks), checks=checks, seconds=0.01)

    provider = _use(monkeypatch, Scripted(), SiteQuality())
    logs: list[str] = []
    report = review.run_review(project, "site", kind="outdoor", settings=_settings(), creds=CREDS, logger=logs.append)

    assert provider.done
    assert fence in OutdoorDomain(project, "site", mode="outdoor").load_base().elements
    assert "score guard: turn" in "\n".join(logs) and "took back the edits of the turn" in "\n".join(logs)
    assert report.deleted == 0 and report.score_after >= report.score_before


# ------------------------------------------------------------------------------------------------ unit level

def test_regressions_ignore_export_checks_and_small_noise() -> None:
    def card(**scores: float) -> Scorecard:
        checks = [Check(id=key.replace("_", ".", 1), title_de="", title_en=key, weight=1.0, score=value, passed=value >= 1,
                        details="", element_ids=[]) for key, value in scores.items()]
        return Scorecard(kind="indoor", scope="x", score=weighted_score(checks), checks=checks, seconds=0.0)

    before = card(indoor_extent=1.0, indoor_dxf_labels=1.0, indoor_ifc_valid=1.0, indoor_room_names=1.0)
    after = card(indoor_extent=0.997, indoor_dxf_labels=0.9, indoor_ifc_valid=0.5, indoor_room_names=0.9)
    found = score_guard.regressions(before, after, turn=2, label="turn 2")
    assert [item.check_id for item in found] == ["indoor.room_names"]
    assert score_guard.guard_score(after) == pytest.approx(100 * (0.997 + 0.9) / 2)


def test_hard_vetoes_ignore_window_deleted_with_host_wall_but_veto_standalone_window_loss(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    before = make_plan()
    guard = score_guard.ScoreGuard(
        project=project, scope=LEVEL_ID, kind="indoor", domain=domain,
        score=lambda _model: None, log=lambda _line: None,
    )

    with_wall = copy.deepcopy(before)
    with_wall.walls = [wall for wall in with_wall.walls if wall.id != "W001"]
    with_wall.openings = [opening for opening in with_wall.openings if opening.id != "O002"]
    assert guard._hard_vetoes({"W001", "O002"}, before, with_wall) == {}

    window_only = copy.deepcopy(before)
    window_only.openings = [opening for opening in window_only.openings if opening.id != "O002"]
    vetoes = guard._hard_vetoes({"O002"}, before, window_only)
    assert "O002" in vetoes and "window coverage fell" in vetoes["O002"]


def test_hard_vetoes_keep_glass_front_with_window_points_and_allow_empty_glazed_wall(tmp_path: Path) -> None:
    import numpy as np

    from assistant_synthetic import CEILING_Z, FLOOR_Z
    from samcloud.assistant.pointcloud import ProjectCloud

    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    before = make_plan()
    before.openings[1].sill_m = 0.0
    before.openings[1].head_m = 2.3
    before.openings[0].glazed = True

    xs = np.linspace(1.5, 2.5, 10)
    zs = FLOOR_Z + np.linspace(1.0, 2.0, 5)
    pts = np.array([[x, 0.0, z] for x in xs for z in zs], dtype=float)
    cls = np.full(len(pts), 6, dtype=np.uint8)
    cloud = ProjectCloud(pts, cls, units_per_metre=1.0, floor_z=FLOOR_Z, ceiling_z=CEILING_Z)

    guard = score_guard.ScoreGuard(
        project=project, scope=LEVEL_ID, kind="indoor", domain=domain,
        score=lambda _model: None, log=lambda _line: None,
    )
    guard._cloud = cloud

    glass_front = copy.deepcopy(before)
    glass_front.walls = [wall for wall in glass_front.walls if wall.id != "W001"]
    glass_front.openings = [opening for opening in glass_front.openings if opening.id != "O002"]
    vetoes = guard._hard_vetoes({"W001", "O002"}, before, glass_front)
    assert {"W001", "O002"} <= set(vetoes) and "window coverage fell" in vetoes["W001"]

    empty_wall = copy.deepcopy(before)
    empty_wall.walls = [wall for wall in empty_wall.walls if wall.id != "W005"]
    empty_wall.openings = [opening for opening in empty_wall.openings if opening.id != "O001"]
    assert guard._hard_vetoes({"W005", "O001"}, before, empty_wall) == {}
