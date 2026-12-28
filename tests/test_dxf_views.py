# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""DXF and IFC as two views of one model: sidebar folder, addresses, shared cards, export queue and update state."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nicegui import ElementFilter, ui
from nicegui.testing.user_simulation import user_simulation
from starlette.requests import Request

from assistant_synthetic import LEVEL_ID
from samcloud.app import export_queue, layout, splat_jobs
from samcloud.app.pages import dxf as dxf_page
from samcloud.app.state import state as app_state
from samcloud.assistant.service import AssistantService
from samcloud.dxf.job_runner import DxfJobRunner
from samcloud.dxf.state import load_state, save_state
from test_ai_review_dxf_page import _report
from test_assistant_live_update import _new_ifc, _order, _rename_provider
from test_assistant_panel import (
    _ask,
    _chips,
    _dxf_user,
    _element,
    _enable_assistant,
    _eventually,
    _has,
    _pick,
    _project,
    _set,
)
from test_dxf_gui import _result_project, _write_bim

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

PLAN, IFC = "/dxf", "/dxf/ifc"  # addresses of the test routes (the app serves the plan at /dxf/plan)


class HeldJobs:
    """Recorded DXF jobs that run until the test ends them."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.options: list[dict[str, Any]] = []
        self.record: dict[str, Any] = {"action": "", "state": "idle", "fraction": 0.0, "stage": "", "message": ""}

        def start(_runner: DxfJobRunner, action: str, las: Any, level: str | None = None, **options: Any) -> None:
            self.calls.append((action, level))
            self.options.append(options)
            self.record = {**self.record, "action": action, "state": "running", "message": ""}

        monkeypatch.setattr(DxfJobRunner, "start", start)
        monkeypatch.setattr(DxfJobRunner, "status", lambda _runner: dict(self.record))
        monkeypatch.setattr(DxfJobRunner, "is_running", lambda _runner: self.record["state"] == "running")

    def end(self, state: str = "done", message: str = "") -> None:
        self.record = {**self.record, "state": state, "message": message}


def _shown(user: Any, marker: str) -> bool:
    """The banner exists all the time; it is only shown while it has something to say."""
    with user:
        return any(element.visible for element in ElementFilter(marker=marker))


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> HeldJobs:
    monkeypatch.setattr(export_queue, "_PAGE_STATES", {})  # ``tick`` works for every project another test left behind
    return HeldJobs(monkeypatch)


# ------------------------------------------------------------------------------------------------- addresses, sidebar


def _request(query: str) -> Request:
    return Request({"type": "http", "method": "GET", "path": "/dxf", "query_string": query.encode(), "headers": []})


def test_old_address_redirects_to_the_dxf_view_with_its_query() -> None:
    assert dxf_page.redirect_to_plan(_request("")).headers["location"] == "/dxf/plan"
    response = dxf_page.redirect_to_plan(_request("level=EG&x=a%20b"))
    assert response.status_code == 307 and response.headers["location"] == "/dxf/plan?level=EG&x=a%20b"


def test_application_serves_both_views_and_the_redirect(monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.app import application

    routes: dict[str, Any] = {}

    def register(path: str, **_kwargs: Any) -> Any:
        return lambda handler: routes.__setitem__(path, handler)

    monkeypatch.setattr(application, "ui", SimpleNamespace(page=register))
    timers: list[Any] = []
    monkeypatch.setattr(application, "app", SimpleNamespace(
        get=register, add_static_files=lambda *_args: None, timer=lambda *args: timers.append(args)))
    application.create_application()
    assert timers == [(1.0, export_queue.tick), (1.0, splat_jobs.tick)]
    assert routes["/dxf"] is application.dxf.redirect_to_plan
    assert routes["/dxf/plan"] is application.dxf.render_plan
    assert routes["/dxf/ifc"] is application.dxf.render_ifc


def _shell(path: str) -> Any:
    def route() -> None:
        layout.render_page("Views", lambda: None, current_path=path)

    route.__module__ = "tests.dxf_views_route"
    return route


@pytest.mark.anyio
async def test_sidebar_folder_opens_closes_and_marks_the_shown_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_state, "active_project_directory", _project(tmp_path, ifc=False))
    async with user_simulation(root=lambda: None) as user:
        for path in ("/", "/dxf/plan", "/dxf/ifc"):
            ui.page(path if path != "/" else "/shell")(_shell(path))
        await user.open("/shell")
        folder = _element(user, "nav-dxf")
        assert folder.props["aria-expanded"] == "false" and "sam-nav-folder-active" not in folder.classes
        await user.should_not_see(marker="nav-dxf-plan")
        user.find(marker="nav-dxf").click()
        await user.should_see("DXF", marker="nav-dxf-plan")
        await user.should_see("IFC", marker="nav-dxf-ifc")
        assert folder.props["aria-expanded"] == "true"
        assert folder.props["aria-controls"] == _element(user, "nav-dxf-children").html_id
        user.find(marker="nav-dxf").click()
        await user.should_not_see(marker="nav-dxf-plan")

        user.find(marker="nav-dxf").click()
        user.find(marker="nav-dxf-ifc").click()
        await _eventually(lambda: user.back_history[-1] == "/dxf/ifc" and _has(user, "nav-dxf-ifc"))
        for path, active, other in (("/dxf/ifc", "nav-dxf-ifc", "nav-dxf-plan"), ("/dxf/plan", "nav-dxf-plan", "nav-dxf-ifc")):
            await user.open(path)
            folder = _element(user, "nav-dxf")
            assert folder.props["aria-expanded"] == "true" and "sam-nav-folder-active" in folder.classes
            assert "sam-nav-active" in _element(user, active).classes
            assert _element(user, active).props["aria-current"] == "page"
            assert "sam-nav-active" not in _element(user, other).classes


# ------------------------------------------------------------------------------------------------- shared cards


@pytest.mark.anyio
async def test_indoor_views_share_the_cards_and_show_only_their_own_viewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    (project / "reports").mkdir(exist_ok=True)
    (project / "reports" / f"ai_review_{LEVEL_ID}.json").write_text(json.dumps(_report()), encoding="utf-8")
    async with _dxf_user(project, monkeypatch) as user:
        for path, view, hidden in ((PLAN, "result-canvas", "ifc-card"), (IFC, "ifc-viewer", "result-canvas")):
            await user.open(path)
            await user.should_see(marker=view)
            assert not _has(user, hidden)
            card = "ifc-card" if view == "ifc-viewer" else view
            order = ("run-all", card, "export-card", "ai-review-card", "assistant-panel")
            assert _order(user, order) == list(order)  # the assistant stays below the view
            assert _element(user, "download-ifc").enabled
            assert _has(user, "advanced") is (path == PLAN)
    assert held.calls == []


@pytest.mark.anyio
async def test_outdoor_views_share_the_cards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs) -> None:
    project = _result_project(tmp_path, "OutdoorViews")
    _write_bim(project)
    async with _dxf_user(project, monkeypatch) as user:
        for path, view, hidden in ((PLAN, "result-canvas", "ifc-card"), (IFC, "ifc-viewer", "result-canvas")):
            await user.open(path)
            await user.should_see(marker=view)
            assert not _has(user, hidden)
            card = "ifc-card" if view == "ifc-viewer" else view
            assert _order(user, ("run-all", card, "export-card")) == ["run-all", card, "export-card"]


@pytest.mark.anyio
async def test_storey_selection_and_unsent_text_survive_the_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    state = load_state(project)
    state.levels = [*state.levels, {**state.levels[0], "id": "og", "name": "OG", "floor_z": 3.0, "ceiling_z": 5.8}]
    save_state(project, state)
    async with _dxf_user(project, monkeypatch) as user:
        assert _element(user, "storey-picker").value is None
        _set(user, "storey-picker", LEVEL_ID)
        await user.should_see(marker="assistant-panel")
        _pick(user, 4.01, 2.48)
        assert await _chips(user) == ["Door O001 (0.90 m)"]
        _set(user, "assistant-input", "make it wider")
        await user.open(IFC)
        await user.should_see(marker="assistant-panel")
        assert _element(user, "storey-picker").value == LEVEL_ID
        assert await _chips(user) == ["Door O001 (0.90 m)"]
        assert _element(user, "assistant-input").value == "make it wider"


# ------------------------------------------------------------------------------------------------- edits, updates


@pytest.mark.anyio
@pytest.mark.parametrize("edited, opened", [(PLAN, IFC), (IFC, PLAN)])
async def test_edit_exports_both_and_goes_on_after_the_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs, edited: str, opened: str
) -> None:
    _enable_assistant()
    project = _project(tmp_path)
    _rename_provider(monkeypatch)
    async with _dxf_user(project, monkeypatch, edited) as user:
        await user.should_see(marker="assistant-panel")
        assert not _shown(user, "view-updating") and not _shown(user, "view-update-failed")
        await _ask(user, "Raum umbenennen", "Raum R002 heisst jetzt Gast.")
        user.find(marker="assistant-accept").click()
        await _eventually(lambda: held.calls == [("export", LEVEL_ID)])
        await user.should_see(marker="view-updating")
        left = user._client
        await user.open(opened)
        left.delete()  # the browser closed the first page: only the opened view is left to go on
        await user.should_see(marker="view-updating")
        held.end()
        await _eventually(lambda: held.calls == [("export", LEVEL_ID), ("export_ifc", LEVEL_ID)])
        if opened == PLAN:  # the DXF is written, only the IFC is still running
            assert not _shown(user, "view-updating")
            assert "e" in _element(user, "result-canvas").props["payload-url"].split("&v=")[1]
        else:
            await user.should_see(marker="view-updating")
            before = _element(user, "ifc-viewer").props["src"]
            _new_ifc(project)
        held.end()
        await _eventually(
            lambda: _has(user, "assistant-export-status")
            and "DXF and IFC show the change" in _element(user, "assistant-export-status").text
        )
        assert not _shown(user, "view-updating") and not _shown(user, "view-update-failed")
        if opened == IFC:
            await _eventually(lambda: _has(user, "ifc-viewer") and _element(user, "ifc-viewer").props["src"] != before)
    assert len(held.calls) == 2
    assert [edit["status"] for edit in AssistantService(project, LEVEL_ID).edits()] == ["active"]


@pytest.mark.anyio
async def test_export_that_ended_between_two_pages_is_continued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs
) -> None:
    project = _project(tmp_path)
    shared = export_queue.page_state_for(project)
    shared.job, shared.queue = "export", [("export_ifc", LEVEL_ID)]
    held.record = {**held.record, "action": "export", "state": "done"}
    async with _dxf_user(project, monkeypatch, IFC) as user:
        await user.should_see(marker="view-updating")
        await _eventually(lambda: held.calls == [("export_ifc", LEVEL_ID)])


@pytest.mark.anyio
async def test_failed_export_is_shown_until_the_next_one_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs
) -> None:
    project = _project(tmp_path)
    async with _dxf_user(project, monkeypatch, IFC) as user:
        user.find(marker="run-all").click()
        await user.should_see("Updating the IFC model", marker="view-updating")
        held.end("failed", "disk full")
        await _eventually(lambda: _shown(user, "view-update-failed"))
        assert "disk full" in _element(user, "view-update-failed").text and not _shown(user, "view-updating")
        await user.open(PLAN)
        await user.should_see("disk full", marker="view-update-failed")
        user.find(marker="run-all").click()
        await user.should_see("Updating the DXF plan", marker="view-updating")
        await user.should_not_see(marker="view-update-failed")
        held.end()
        await _eventually(lambda: not _shown(user, "view-updating"))
        assert not _shown(user, "view-update-failed")


# ------------------------------------------------------------------------------------------------- manual steps


def _page(project: Path, monkeypatch: pytest.MonkeyPatch) -> dxf_page.DxfPage:
    monkeypatch.setattr(dxf_page.ui, "notify", lambda *_args, **_kwargs: None)
    page = dxf_page.DxfPage(dxf_page.DxfPageController(project))
    page.body = SimpleNamespace(refresh=lambda: page.refreshed.append(True))
    page.refreshed = []
    return page


def test_manual_clean_plan_exports_dxf_and_ifc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs
) -> None:
    page = _page(_project(tmp_path), monkeypatch)
    page.start("clean_plan", LEVEL_ID)
    assert page.view_is_updating(True)
    for _step in range(4):
        held.end()
        page.poll()
    assert held.calls == [("clean_plan", LEVEL_ID), ("export", LEVEL_ID), ("export_ifc", LEVEL_ID)]
    assert held.options[1]["variant"] == "ortho"
    assert page.shared.queue == [] and page.shared.job is None and page.shared.failed == {}


def test_manual_dxf_export_is_followed_by_the_ifc_of_each_storey(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs
) -> None:
    page = _page(_project(tmp_path), monkeypatch)
    for level in (LEVEL_ID, None):  # one storey / "export all"
        held.calls.clear()
        page.start("export", level)
        for _step in range(3):
            held.end()
            page.poll()
        assert held.calls == [("export", level), ("export_ifc", LEVEL_ID)]


def test_failed_manual_step_exports_nothing_and_marks_both_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs
) -> None:
    page = _page(_project(tmp_path), monkeypatch)
    page.start("clean_plan", LEVEL_ID)
    held.end("failed", "no segmentation")
    page.poll()
    page.poll()
    assert held.calls == [("clean_plan", LEVEL_ID)] and page.shared.queue == []
    assert set(page.shared.failed) == {("plan", LEVEL_ID), ("ifc", LEVEL_ID)}
    assert "no segmentation" in page.shared.failed[("ifc", LEVEL_ID)]


def test_steps_that_leave_the_model_alone_export_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs
) -> None:
    page = _page(_project(tmp_path), monkeypatch)
    for action in ("ortho", "segment", "generate", "preview", "run_all"):
        assert page.follow_up_exports(action, LEVEL_ID) == []
    outdoor = _page(_result_project(tmp_path, "OutdoorSteps"), monkeypatch)
    assert outdoor.follow_up_exports("clean_plan", None) == [("export", None)]  # no IFC job outdoors
    assert outdoor.follow_up_exports("export", None) == []


def test_the_page_tells_that_a_detection_put_storeys_aside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs) -> None:
    project = _project(tmp_path)
    page, told = _page(project, monkeypatch), []
    monkeypatch.setattr(dxf_page.ui, "notify", lambda text, **_values: told.append(text))
    monkeypatch.setattr(dxf_page, "t", lambda key, **values: f"{key} {values.get('names', '')}")
    for names in ({LEVEL_ID: "EG"}, None):
        page.start("prepare_levels")
        state = load_state(project)
        state.levels_meta = {"source": "detected", **({"set_aside": names} if names else {})}
        save_state(project, state)
        page.assistant = object() if names else None
        told.clear()
        held.end()
        page.poll()
        assert ("assistant.panel.storeys_set_aside EG" in told) == bool(names)
        assert page.assistant is None


def test_the_page_tells_where_the_replaced_storeys_are(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs) -> None:
    from samcloud.dxf.storey_files import keep_replaced_storeys

    project = _project(tmp_path)
    page, told = _page(project, monkeypatch), []
    monkeypatch.setattr(dxf_page.ui, "notify", lambda text, **_values: told.append(text))
    for replaced in (True, False, True):  # twice within one second: two folders
        page.start("prepare_levels")
        folder = keep_replaced_storeys(project, load_state(project).levels, {"source": "user"}, []) if replaced else None
        told.clear()
        held.end()
        page.poll()
        kept = [text for text in told if "outdated_storeys" in text]
        assert len(kept) == int(replaced) and all(folder.relative_to(project).as_posix() in text for text in kept)


# ------------------------------------------------------------------------------------------------- export queue of the app


def _storeys(project: Path, *names: str) -> None:
    state = load_state(project)
    state.levels = [*state.levels, *({**state.levels[0], "id": name, "name": name} for name in names)]
    save_state(project, state)


def test_queue_finishes_without_any_page_and_starts_each_export_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs
) -> None:
    page = _page(_project(tmp_path), monkeypatch)
    page.request_assistant_exports()
    for _step in range(2):  # the user is on the start page: only the app timer runs
        export_queue.tick()
        assert len(held.calls) == _step + 1
        held.end()
        export_queue.tick()
        export_queue.tick()
        page.poll()  # a page that polls as well does not start it again
    assert held.calls == [("export", LEVEL_ID), ("export_ifc", LEVEL_ID)]
    assert page.shared.outcome["state"] == "done" and page.shared.runs == 2


def test_unreadable_project_state_is_logged_once_and_the_queue_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs, caplog: pytest.LogCaptureFixture
) -> None:
    page = _page(_project(tmp_path), monkeypatch)
    page.request_assistant_exports()

    def broken(*_args: Any) -> None:
        raise ValueError("broken state file")

    monkeypatch.setattr(page.controller, "refresh_state", broken)
    held.end()
    for _second in range(5):
        export_queue.tick()
    assert held.calls == [("export", LEVEL_ID), ("export_ifc", LEVEL_ID)]
    assert len([record for record in caplog.records if record.levelname == "ERROR"]) == 1
    monkeypatch.setattr(export_queue, "advance", broken)
    for _second in range(5):  # any other lasting error: also once
        export_queue.tick()
    assert len([record for record in caplog.records if record.levelname == "ERROR"]) == 2


def test_newer_plan_outdates_the_dxf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    controller = _page(_project(tmp_path), monkeypatch).controller
    dxf = controller.exported_clean_dxf(LEVEL_ID)
    dxf.parent.mkdir(parents=True, exist_ok=True)
    dxf.write_text("0", encoding="utf-8")
    plan = controller.plan_cache_dir(LEVEL_ID, "ortho") / "plan_model.json"
    stamp = plan.stat().st_mtime
    os.utime(dxf, (stamp + 100, stamp + 100))
    assert not controller.export_outdated(LEVEL_ID, "plan")
    os.utime(plan, (stamp + 200, stamp + 200))
    assert controller.export_outdated(LEVEL_ID, "plan")


def test_second_tab_reloads_when_both_runs_ended_between_its_polls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs
) -> None:
    project = _project(tmp_path)
    first, second = _page(project, monkeypatch), _page(project, monkeypatch)
    second.poll()
    first.request_assistant_exports()
    for _step in range(2):
        held.end()
        first.poll()
    assert second.refreshed == []
    second.poll()
    assert second.refreshed == [True]
    second.poll()
    assert second.refreshed == [True] and first.refreshed == [True]


def test_errors_belong_to_one_storey(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs) -> None:
    project = _project(tmp_path)
    _storeys(project, "og")
    page = _page(project, monkeypatch)
    page.start("clean_plan", "og")
    held.end("failed", "no ceiling")
    page.poll()
    page.compute_level = LEVEL_ID
    assert page.view_error() == ""
    page.compute_level = "og"
    assert "no ceiling" in page.view_error()
    page.start("run_all", LEVEL_ID)
    held.end()
    page.poll()
    assert "no ceiling" in page.view_error()  # another storey worked: this one is still missing
    page.start("run_all", None)
    held.end()
    page.poll()
    assert page.shared.failed == {}


def test_outdoor_without_environment_chain_never_waits_for_an_ifc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs
) -> None:
    page = _page(_result_project(tmp_path, "OutdoorNoIfc"), monkeypatch)
    page.start("run_all")
    assert page.view_is_updating(True)
    page.view = "ifc"
    assert not page.view_is_updating(True)
    held.end("failed", "disk full")
    page.poll()
    assert page.view_error() == ""
    page.view = "plan"
    assert "disk full" in page.view_error()


@pytest.mark.anyio
async def test_outdated_export_after_a_restart_is_shown_and_redone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs
) -> None:
    project = _project(tmp_path)
    async with _dxf_user(project, monkeypatch, IFC) as user:
        assert not _shown(user, "view-outdated")
        edits = project / "products" / "assistant" / LEVEL_ID / "edits.json"  # accepted, then the app was closed
        edits.parent.mkdir(parents=True, exist_ok=True)
        edits.write_text('{"edits": []}', encoding="utf-8")
        os.utime(edits, (time.time() + 5, time.time() + 5))
        await user.open(IFC)
        await user.should_see("older than the plan", marker="view-outdated")
        user.find(marker="view-update-now").click()
        await _eventually(lambda: held.calls == [("export", LEVEL_ID)])
        await user.should_see(marker="view-updating")
        assert not _shown(user, "view-outdated")
        held.end()
        await _eventually(lambda: held.calls == [("export", LEVEL_ID), ("export_ifc", LEVEL_ID)])


def test_newer_scene_outdates_the_outdoor_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _result_project(tmp_path, "OutdoorScene")
    environment = project / "products" / "environment"
    (environment / "cache").mkdir(parents=True)
    (environment / "state.json").write_text("{}", encoding="utf-8")
    controller = _page(project, monkeypatch).controller
    assert controller.uses_environment_chain
    scene = environment / "cache" / "scene.pkl"
    dxf, ifc = controller.exported_clean_dxf(None), project / "products" / "bim" / "site" / "site.ifc"
    for path in (scene, dxf, ifc):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("0", encoding="utf-8")
        os.utime(path, (1000, 1000 if path == scene else 1060))
    assert not controller.export_outdated(None, "plan") and not controller.export_outdated(None, "ifc")
    os.utime(scene, (1100, 1100))
    assert controller.export_outdated(None, "plan") and controller.export_outdated(None, "ifc")
    monkeypatch.setattr(type(controller), "environment_running", lambda self: True)
    assert not controller.export_outdated(None, "plan")  # the running chain publishes them at its end


# ------------------------------------------------------------------------------------------------- next to a Gaussian splat


@pytest.fixture
def splat(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """``running``: the project whose splat is being computed; ``started``: splats that left their queue."""
    state: dict[str, Any] = {"running": None, "started": []}
    monkeypatch.setattr(splat_jobs, "running_project", lambda: state["running"])
    monkeypatch.setattr(splat_jobs, "_launch", state["started"].append)
    monkeypatch.setattr(splat_jobs, "_waiting", [])
    monkeypatch.setattr(splat_jobs, "_processes", {})
    monkeypatch.setattr(app_state.processing, "any_running", lambda: False)
    return state


@pytest.mark.parametrize("missing_plan", [False, True])
def test_queued_full_computation_waits_for_the_splat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs, splat: dict[str, Any], missing_plan: bool
) -> None:
    page = _page(_project(tmp_path), monkeypatch)
    if missing_plan:  # the export turns into the full computation
        monkeypatch.setattr(page.controller, "assistant_export_ready", lambda _level: False)
    splat["running"] = tmp_path / "Other"
    assert page.request_exports([("export" if missing_plan else "run_all", LEVEL_ID)])
    for _second in range(3):
        export_queue.tick()
        page.poll()
    assert held.calls == [] and len(page.shared.queue) == 1
    assert page.shared.outcome["state"] is None and page.shared.failed == {}

    splat_jobs._waiting.append(tmp_path / "Next")  # the next splat does not overtake the waiting computation
    splat["running"] = None
    splat_jobs.tick()
    assert splat["started"] == []
    export_queue.tick()
    assert held.calls == [("run_all", LEVEL_ID)] and page.shared.queue == []
    splat_jobs.tick()
    assert splat["started"] == []
    held.end()
    export_queue.tick()
    splat_jobs.tick()
    assert splat["started"] == [tmp_path / "Next"] and page.shared.outcome["state"] == "done"


def test_quick_exports_do_not_wait_for_the_splat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs, splat: dict[str, Any]
) -> None:
    page = _page(_project(tmp_path), monkeypatch)
    splat["running"] = tmp_path / "Other"
    page.request_exports([("export", LEVEL_ID), ("export_ifc", LEVEL_ID)])
    held.end()
    export_queue.tick()
    assert held.calls == [("export", LEVEL_ID), ("export_ifc", LEVEL_ID)]


def test_started_computation_waits_for_the_splat_with_its_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs, splat: dict[str, Any]
) -> None:
    page = _page(_project(tmp_path), monkeypatch)
    splat["running"] = tmp_path / "Other"
    page.start("run_all", None, force=True)
    page.start("run_all", None, force=True)  # a second click changes nothing
    assert held.calls == [] and page.shared.queue == [("run_all", None)]
    splat["running"] = None
    page.poll()
    assert held.calls == [("run_all", None)] and held.options[0]["force"] is True
    assert page.shared.forced is None


@pytest.mark.anyio
async def test_waiting_computation_is_shown_and_can_be_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: HeldJobs, splat: dict[str, Any]
) -> None:
    project = _project(tmp_path)
    splat["running"] = tmp_path / "Other"
    async with _dxf_user(project, monkeypatch) as user:
        state = export_queue.page_state_for(project)
        state.queue = [("run_all", None)]
        await _eventually(lambda: "Gaussian Splat" in _element(user, "job-stage").text or "Gaussian splat" in _element(user, "job-stage").text)
        user.find("Cancel").click()
        await _eventually(lambda: state.queue == [])
        await _eventually(lambda: "Gaussian" not in _element(user, "job-stage").text)
    assert held.calls == []


def test_environment_computation_waits_for_the_splat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, splat: dict[str, Any]
) -> None:
    monkeypatch.setattr(export_queue, "_PAGE_STATES", {})
    started: list[tuple[Any, ...]] = []
    monkeypatch.setattr(export_queue.env_job, "start_environment_job",
                        lambda _project, rerun_all, steps, cad_only: started.append((rerun_all, steps, cad_only)))
    state = export_queue.page_state_for(tmp_path)
    state.controller = SimpleNamespace(uses_environment_chain=True, environment_running=lambda: False, blocked_message=None, project_dir=tmp_path)
    splat["running"] = tmp_path / "Other"
    state.queue = [("env:", None)]
    state.forced = ("env:", None)
    export_queue.tick()
    assert started == [] and state.queue
    splat["running"] = None
    export_queue.tick()
    assert started == [(True, None, False)] and not state.queue


@pytest.mark.anyio
async def test_waiting_environment_run_can_be_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, splat: dict[str, Any]
) -> None:
    project = _result_project(tmp_path, "OutdoorScene")
    environment = project / "products" / "environment"
    environment.mkdir(parents=True)
    (environment / "state.json").write_text("{}", encoding="utf-8")
    started: list[Any] = []
    monkeypatch.setattr(export_queue.env_job, "start_environment_job", lambda *args, **_options: started.append(args))
    splat["running"] = tmp_path / "Other"
    async with _dxf_user(project, monkeypatch) as user:
        def button() -> Any:
            return next(item for item in _elements(user, ui.button) if item.text == "Cancel" and item.props.get("icon") == "stop")

        state = export_queue.page_state_for(project)
        await _eventually(lambda: _has(user, "env-stage"))
        assert not button().visible
        state.queue, state.forced = [("env:", None)], ("env:", None)
        await _eventually(lambda: "splat" in _element(user, "env-stage").text.lower() and button().visible)
        user.find("Cancel").click()
        await _eventually(lambda: state.queue == [] and state.forced is None)
        await _eventually(lambda: not button().visible and "splat" not in _element(user, "env-stage").text.lower())
        splat["running"] = None
        export_queue.tick()

        # the run itself has no cancel button, whatever else is waiting
        monkeypatch.setattr(dxf_page.DxfPageController, "environment_running", lambda self: True)
        state.queue, splat["running"] = [("env:", None)], tmp_path / "Other"
        await _eventually(lambda: "splat" not in _element(user, "env-stage").text.lower())
        assert not button().visible
        state.queue = []
    assert started == []


def _elements(user: Any, kind: type) -> list[Any]:
    with user.client:
        return list(ElementFilter(kind=kind))
