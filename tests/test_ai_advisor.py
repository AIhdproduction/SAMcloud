# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""AI co-decision in the geometry scripts (samcloud.assistant.advisor): switch, answers, fallbacks, budgets and hooks."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon

from samcloud.assistant import advisor as advisor_module
from samcloud.assistant.advisor import Advisor, build_advisor, codecide_run, using
from samcloud.assistant.providers.base import ProviderTimeout, Unreachable
from samcloud.assistant.settings import AssistantSettings
from test_assistant_agent import FakeProvider, say


def _answer(choice: str, confidence: float = 0.8) -> object:
    return say(json.dumps({"choice": choice, "confidence": confidence, "reason": "test"}))


def _advisor(tmp_path, script, **settings) -> Advisor:
    return Advisor(tmp_path, "site", AssistantSettings(**settings), FakeProvider(list(script)), model="fake-model")


class _Stub:
    """Advisor stand-in for the hook tests: scripted answer, records the questions."""

    def __init__(self, answer):
        self.answer, self.questions, self.z_hint = answer, [], None

    def ask(self, topic, question, options, *, photos=(), context=None, default=None):
        self.questions.append({"topic": topic, "options": list(options), "default": default})
        return self.answer

    def site_photos(self, xy, z_range=None, alternatives=()):
        return []


# ------------------------------------------------------------------------------------------------------------ switch


def test_off_builds_no_advisor_and_calls_no_provider(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda *a, **k: called.append(a))
    monkeypatch.setenv(advisor_module.ENV_CODECIDE, "0")
    assert build_advisor(tmp_path, "site", ai_review=True)[0] is None
    monkeypatch.delenv(advisor_module.ENV_CODECIDE)
    advisor, reason = build_advisor(tmp_path, "site", ai_review=True)  # inside pytest without the explicit switch: off
    assert advisor is None and reason == "inside a test run"
    with codecide_run(tmp_path, "site", ai_review=True) as active:
        assert active is None and advisor_module.current() is None
    assert not called and not (tmp_path / "reports").exists()


def test_switch_on_builds_the_providers_advisor(tmp_path, monkeypatch):
    fake = FakeProvider([_answer("arc")])
    monkeypatch.setenv(advisor_module.ENV_CODECIDE, "1")
    monkeypatch.setattr("samcloud.dxf.ai_review.check_active", lambda override, settings: (True, ""))
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: fake)
    monkeypatch.setattr("samcloud.assistant.credentials.load_ai_credentials", lambda: {})
    lines = []
    with codecide_run(tmp_path, "site", provider="ollama", model="fake-model", log=lines.append) as active:
        assert active is not None and advisor_module.current() is active
        assert active.ask("corner_shape", "round?", ["sharp", "arc"], default="sharp") == "arc"
    assert advisor_module.current() is None
    report = json.loads((tmp_path / "reports" / "ai_advisor_site.json").read_text(encoding="utf-8"))
    assert report["questions"] == 1 and report["used"] == 1 and report["changed"] == 1
    assert lines and lines[0].startswith("KI-Mitsprache") and "1 übernommen" in lines[0]


def test_project_can_switch_co_decide_off(tmp_path, monkeypatch):
    monkeypatch.setattr("samcloud.dxf.ai_review.project_override", lambda project: {"co_decide": False})
    monkeypatch.setattr("samcloud.dxf.ai_review.run_override", lambda ai_review, project: True)
    monkeypatch.delenv(advisor_module.ENV_CODECIDE, raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert build_advisor(tmp_path, "site")[1] == "co_decide off"


# ------------------------------------------------------------------------------------------------------------ answers


def test_answer_used_and_same_question_asked_once(tmp_path):
    advisor = _advisor(tmp_path, [_answer("Büro")])
    for _ in range(2):
        assert advisor.ask("room_type", "which?", ["Büro", "Schlafen"], default="Schlafen") == "Büro"
    assert len(advisor.provider.requests) == 1
    request = advisor.provider.requests[0]
    assert request[0].role == "system" and "JSON" in request[0].content and "Büro, Schlafen" in request[1].content


@pytest.mark.parametrize("step, fallback", [
    (say("I think it is an arc"), "bad answer"),          # no JSON
    (_answer("window"), "bad answer"),                    # not one of the options
    (ProviderTimeout("slow"), "timeout"),
    (Unreachable("down"), "error"),
])
def test_error_timeout_or_bad_answer_falls_back(tmp_path, step, fallback):
    advisor = _advisor(tmp_path, [step])
    assert advisor.ask("corner_shape", "round?", ["sharp", "arc"], default="sharp") is None
    assert advisor.entries[-1]["fallback"].startswith(fallback) and not advisor.entries[-1]["used"]


def test_hanging_provider_is_abandoned(tmp_path, monkeypatch):
    monkeypatch.setattr(advisor_module, "WATCHDOG_GRACE_S", 0.1)
    advisor = _advisor(tmp_path, [lambda messages: time.sleep(3) or _answer("arc")], co_decide_question_s=0.2)
    started = time.monotonic()
    assert advisor.ask("corner_shape", "round?", ["sharp", "arc"]) is None
    assert time.monotonic() - started < 2.0 and advisor.entries[-1]["fallback"].startswith("timeout")


def test_question_budget_stops_further_requests(tmp_path):
    advisor = _advisor(tmp_path, [_answer("arc"), _answer("arc")], co_decide_max_questions=1)
    assert advisor.ask("corner_shape", "corner 1?", ["sharp", "arc"]) == "arc"
    assert advisor.ask("corner_shape", "corner 2?", ["sharp", "arc"]) is None
    assert len(advisor.provider.requests) == 1 and "question limit" in advisor.stopped
    assert "gestoppt" in advisor.summary_line()


def test_cost_limit_stops_before_the_request(tmp_path):
    advisor = Advisor(tmp_path, "site", AssistantSettings(provider="anthropic", cost_limit_request_usd=0.000001,
                                                       prices_usd_per_mtok={"claude-opus-5-5": {"input": 4.0, "output": 20.0}}),
                      FakeProvider([_answer("arc")]), model="claude-opus-5-5")
    assert advisor.ask("corner_shape", "round?", ["sharp", "arc"]) is None
    assert not advisor.provider.requests and advisor.stopped.startswith("cost limit")


def test_photos_only_for_a_vision_model(tmp_path):
    blind = _advisor(tmp_path, [_answer("arc")])
    blind.ask("corner_shape", "round?", ["sharp", "arc"], photos=[b"\xff\xd8jpeg"])
    assert blind.provider.requests[0][1].images == []
    seeing = Advisor(tmp_path, "site", AssistantSettings(), FakeProvider([_answer("arc")], images=True), model="fake-model")
    seeing.ask("corner_shape", "round?", ["sharp", "arc"], photos=[b"\xff\xd8a", b"\xff\xd8b", b"\xff\xd8c"])
    assert len(seeing.provider.requests[0][1].images) == 2  # co_decide_photos


# ------------------------------------------------------------------------------------------------------------ hooks


def test_room_type_hook_uses_only_an_allowed_answer(tmp_path):
    from samcloud.ortho.vector.room_names import classify_room

    assert classify_room({"bed", "office"}, 14.0) == "Schlafen"  # no advisor: the fixed order
    stub = _Stub("Büro")
    assert classify_room({"bed", "office"}, 14.0, advisor=stub) == "Büro"
    assert stub.questions[0]["options"] == ["Büro", "Schlafen"]
    assert classify_room({"bed", "wardrobe"}, 14.0, advisor=stub) == "Schlafen" and len(stub.questions) == 1  # not ambiguous
    wrong = _advisor(tmp_path, [_answer("Küche")])  # not an option: the rule decides
    with using(wrong):
        assert classify_room({"bed", "office"}, 14.0) == "Schlafen"


def test_opening_hook_decides_weak_evidence_only():
    from samcloud.bim.openings3d.classify import classify_features
    from samcloud.bim.openings3d.config import load_openings_config
    from samcloud.bim.openings3d.frames import FrameFeatures

    weak = FrameFeatures(ceiling_m=2.5, head_m=None, headroom_m=None, head_used_m=2.0, jamb_cov={"left": 0.0, "right": 0.0},
                         frame_jambs=[], door_fraction=0.3, free_fraction=0.5, side_wall_cov={"left": 1.0, "right": 1.0}, floor_fraction=1.0)
    config = load_openings_config()
    assert classify_features(weak, config, seeded=True)[0] == "door"
    stub = _Stub("none")
    kind, reason = classify_features(weak, config, seeded=True, advisor=stub)
    assert kind == "none" and reason.startswith("AI advisor") and stub.questions[0]["default"] == "door"
    assert classify_features(weak, config, seeded=True, advisor=_Stub(None))[0] == "door"
    framed = FrameFeatures(ceiling_m=2.5, head_m=2.05, headroom_m=0.45, head_used_m=2.0, jamb_cov={"left": 0.8, "right": 0.8},
                           frame_jambs=["left", "right"], head_frame=True, side_wall_cov={"left": 1.0, "right": 1.0}, floor_fraction=1.0)
    never = _Stub("none")
    assert classify_features(framed, config, advisor=never)[0] == "door" and not never.questions


def test_corner_hook_turns_an_uncertain_round_corner_into_an_arc():
    from samcloud.buildings.outline_clean import clean_outline

    angles = np.linspace(-np.pi / 2, 0, 6)
    ring = [(10, 10), *map(tuple, np.column_stack((20 + 2 * np.cos(angles), 12 + 2 * np.sin(angles)))), (22, 20), (10, 20)]
    _plain, report = clean_outline(Polygon(ring))
    assert not report["arcs"] and report["candidates"]
    stub = _Stub("arc")
    with using(stub):
        _round, report = clean_outline(Polygon(ring))
    assert report["arcs"] and report["arcs"][0].get("evidence") == "ai" and stub.questions[0]["options"] == ["sharp", "arc"]
    with using(_Stub("sharp")):
        _sharp, report = clean_outline(Polygon(ring))
    assert not report["arcs"]


def test_footprint_hook_near_the_plausibility_limit():
    from samcloud.buildings.reconstruct import _choose_footprint

    points = SimpleNamespace(xyz=np.array([[0.0, 0.0, 400.0], [3.0, 3.2, 406.0]]))
    small = Polygon([(0, 0), (3.0, 0), (3.0, 3.2), (0, 3.2)])  # 9.6 m2: 4 % below the 10 m2 limit
    assert _choose_footprint(small, points, {}, {}, None).is_empty
    report: dict = {}
    assert not _choose_footprint(small, points, {}, report, None, advisor=_Stub("facade_arrangement")).is_empty
    assert report["ai"] == "facade_arrangement"
    tiny, far = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)]), _Stub("facade_arrangement")
    assert _choose_footprint(tiny, points, {}, {}, None, advisor=far).is_empty and not far.questions  # far below: no question


def test_roof_form_hook_low_confidence_and_borderline_fit(monkeypatch):
    from samcloud.buildings import reconstruct, roof_form

    recognized = {"form": "gable", "confidence": 0.4}
    monkeypatch.setattr(roof_form, "recognize_roof", lambda *a, **k: dict(recognized))
    monkeypatch.setattr(roof_form, "summary", lambda r: {"form": r["form"], "confidence": r["confidence"]})
    monkeypatch.setattr(roof_form, "form_planes", lambda *a, **k: (["planes"], [{"plane": 1}]))
    fits = {"selected": {"roof_rmse_m": 0.10, "roof_p90_m": 0.20}, "candidate": {"roof_rmse_m": 0.10, "roof_p90_m": 0.20}}
    monkeypatch.setattr(reconstruct, "_roof_fit", lambda candidate, check: fits[candidate[0]])
    selected, candidate = ("selected", {"status": "ok"}), ("candidate", {"status": "ok"})
    mesh = (np.array([[0.0, 0.0, 400.0], [5.0, 5.0, 408.0], [0.0, 5.0, 404.0]]), np.array([[0, 1, 2]]))
    footprint, cfg = Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]), {"min_confidence": 0.6, "fit_tolerance_m": 0.02}
    points = SimpleNamespace(xyz=np.zeros((3, 3)))

    def run(advisor):
        return reconstruct._form_candidate(selected, points, [], footprint, 400.0, mesh, cfg, np.zeros((1, 3)), lambda p: candidate, advisor=advisor)

    assert run(None)[0] is selected  # confidence 0.4 < 0.6: measured planes
    chosen, report = run(_Stub("gable"))
    assert chosen is candidate and report["applied"] and report["ai"] == "gable"
    assert run(_Stub("measured_planes"))[0] is selected
    fits["candidate"] = {"roof_rmse_m": 0.13, "roof_p90_m": 0.20}  # the AI's form roof fits 3 cm worse: the fit guard wins
    assert run(_Stub("gable"))[0] is selected
    recognized["confidence"] = 0.9  # confident, slightly worse fit: never asked, never overridden
    never = _Stub("gable")
    assert run(never)[0] is selected and not never.questions


def test_model_choice_hook_when_the_fits_are_close(monkeypatch):
    from samcloud.buildings import canopies, reconstruct

    def model(name):
        return SimpleNamespace(status="ok", heights={}, name=name, vertices=np.array([[0, 0, 400.0], [5, 5, 408.0]]), faces=[], face_roles=[])

    first, second = model("arrangement"), model("facades")
    monkeypatch.setattr(reconstruct, "_reconstruct_closed", lambda *a, **k: second)
    monkeypatch.setattr(canopies, "roof_footprint", lambda *a: Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]))
    fits = iter([{"facade": 0.80, "roof_p90_m": 0.1, "roof_missing": 0.0}, {"facade": 0.78, "roof_p90_m": 0.1, "roof_missing": 0.0}] * 3)
    monkeypatch.setattr(reconstruct, "_model_fit", lambda *a, **k: dict(next(fits)))
    monkeypatch.setattr(canopies, "open_below", lambda *a, **k: None)  # neither model opens a canopy
    cfg = {"buildings": {"footprint": {}, "canopies": {}}}
    checked = {"context_points": SimpleNamespace(xyz=np.zeros((1, 3)), classes=np.zeros(1)), "dtm_sampler": object()}
    assert reconstruct._choose_model(first, None, 1, checked, None, cfg) is second  # +0.02 < the 0.05 gain: previous model
    stub = _Stub("facade_arrangement")
    chosen = reconstruct._choose_model(first, None, 1, checked, None, cfg, advisor=stub)
    assert chosen is first and chosen.heights["footprint_choice"]["ai"] == "facade_arrangement"
    assert reconstruct._choose_model(first, None, 1, checked, None, cfg, advisor=_Stub(None)) is second


def test_model_choice_is_not_asked_when_the_canopy_veto_cannot_run(monkeypatch):
    from samcloud.buildings import canopies, reconstruct

    def model(name):
        return SimpleNamespace(status="ok", heights={}, name=name, vertices=np.array([[0, 0, 400.0], [5, 5, 408.0]]), faces=[], face_roles=[])

    first, second = model("arrangement"), model("facades")
    monkeypatch.setattr(reconstruct, "_reconstruct_closed", lambda *a, **k: second)
    monkeypatch.setattr(canopies, "roof_footprint", lambda *a: Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]))
    fits = iter([{"facade": 0.80, "roof_p90_m": 0.1, "roof_missing": 0.0}, {"facade": 0.78, "roof_p90_m": 0.1, "roof_missing": 0.0}] * 2)
    monkeypatch.setattr(reconstruct, "_model_fit", lambda *a, **k: dict(next(fits)))
    context = SimpleNamespace(xyz=np.zeros((1, 3)), classes=np.zeros(1))
    for kwargs in ({}, {"context_points": context}):  # no context / no DTM sampler: the veto cannot run
        stub = _Stub("facade_arrangement")
        chosen = reconstruct._choose_model(first, None, 1, kwargs, None, {"buildings": {"footprint": {}}}, advisor=stub)
        assert chosen is second and not stub.questions and "ai" not in chosen.heights["footprint_choice"]


def test_model_choice_hook_never_bypasses_the_canopy_veto(monkeypatch):
    from samcloud.buildings import canopies, reconstruct

    def model(name):
        return SimpleNamespace(status="ok", heights={}, name=name, vertices=np.array([[0, 0, 400.0], [5, 5, 408.0]]), faces=[], face_roles=[])

    first, second = model("arrangement"), model("facades")
    monkeypatch.setattr(reconstruct, "_reconstruct_closed", lambda *a, **k: second)
    monkeypatch.setattr(canopies, "roof_footprint", lambda *a: Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]))
    fits = iter([{"facade": 0.80, "roof_p90_m": 0.1, "roof_missing": 0.0}, {"facade": 0.78, "roof_p90_m": 0.1, "roof_missing": 0.0}])
    monkeypatch.setattr(reconstruct, "_model_fit", lambda *a, **k: dict(next(fits)))
    monkeypatch.setattr(canopies, "open_below", lambda m, *a, **k: {"open": True} if m is first else None)  # arrangement opens a canopy
    context = SimpleNamespace(xyz=np.zeros((1, 3)), classes=np.zeros(1))
    stub = _Stub("facade_arrangement")
    chosen = reconstruct._choose_model(first, None, 1, {"context_points": context, "dtm_sampler": object()},
                                       None, {"buildings": {"footprint": {}, "canopies": {}}}, advisor=stub)
    assert chosen is second and not stub.questions and chosen.heights["footprint_choice"]["facade_arrangement"]["open_below"]


def test_report_name_is_sanitised(tmp_path):
    advisor = Advisor(tmp_path, "../level 1", AssistantSettings(), FakeProvider([_answer("arc")]), model="fake-model")
    advisor.ask("corner_shape", "round?", ["sharp", "arc"])
    assert advisor.write_report() == tmp_path / "reports" / "ai_advisor_.._level_1.json"


def test_curb_hook_asks_only_when_edge_and_profile_disagree():
    from samcloud.environment.curb_edges import _ask_curb_source

    axis = np.column_stack((np.linspace(0, 2, 21), np.zeros(21), np.full(21, 400.0)))
    pair = np.stack((axis + [0, 0.05, 0.12], axis + [0, -0.05, 0.0]), axis=1)
    both = np.ones(21, bool)
    curb = SimpleNamespace(id="curb-1")
    stub = _Stub("point_profile")
    assert _ask_curb_source(stub, curb, axis, pair, pair + [0, 0.02, 0], both) is None and not stub.questions  # agree
    assert _ask_curb_source(stub, curb, axis, pair, pair + [0, 0.10, 0], both) == "point_profile"
    assert stub.questions[0]["options"] == ["image_edge", "point_profile"]
    assert _ask_curb_source(None, curb, axis, pair, pair + [0, 0.10, 0], both) is None


def test_claude_subscription_gets_its_photos_through_one_tool_call(tmp_path):
    from samcloud.assistant.providers.base import ToolCall, Usage

    class _Subscription:
        name = "claude_code"

        def __init__(self):
            self.results = []

        def model_info(self, model):
            return SimpleNamespace(supports_images=True)

        def run_agent(self, system, prompt, tools, handler, *, model, timeout, max_turns):
            self.results.append(handler(ToolCall("cc_1", tools[0].name, {})))
            return SimpleNamespace(text='{"choice": "arc", "confidence": 0.9, "reason": "round"}', usage=Usage(10, 5, cost_usd=0.01))

    provider = _Subscription()
    advisor = Advisor(tmp_path, "site", AssistantSettings(), provider, model="claude-opus-5-5")
    assert advisor.ask("corner_shape", "round?", ["sharp", "arc"], photos=[b"\xff\xd8a"]) == "arc"
    (text, images), is_error = provider.results[0]  # handler contract: (content, is_error); content = (text, [image bytes])
    assert images == [b"\xff\xd8a"] and is_error is False and advisor.cost_usd == pytest.approx(0.01)
