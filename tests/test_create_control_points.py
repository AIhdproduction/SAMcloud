# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Ground control points in the project form and before the first start."""

from pathlib import Path

import pytest
from nicegui import events, ui
from nicegui.elements.upload_files import SmallFileUpload

from samcloud.app.i18n import t
from samcloud.app.pages import home
from samcloud.app.state import state
from samcloud.control_points.repository import APRILTAG_CSV_NAME, read_control_points
from samcloud.core import project_manager
from samcloud.engine.pipeline import _resolve_control_points_mode
from test_apriltag_gui import _element, _page_user, _projects_route, _select_by_label, _set

SURVEY = "".join(f"PP_{n},{2700830 + n}.383,1228352.950,460.164\n" for n in range(1, 14)) + "\n\n"
POINTS = Path("control_points/control_points.csv")


@pytest.fixture
def directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(state.projects, "projects_directory", tmp_path / "projects")
    monkeypatch.setattr(ui.navigate, "to", lambda *_: None)
    return state.projects.projects_directory / "survey"


def _fill_form(user, directory: Path) -> None:
    with user:
        next(e for e in user.find(kind=ui.input).elements if e.props.get("label") == t("projects.create.name")).value = "survey"
    _set(user, "image-directory-input", str(directory.parent.parent))


async def _upload(user, text: str = SURVEY, name: str = "survey.csv") -> None:
    upload = _element(user, "control-points-upload")
    with user:
        await upload.handle_uploads([SmallFileUpload(name=name, content_type="text/plain", _data=text.encode())])
    await user.should_see(marker="control-points-summary")


@pytest.mark.anyio
async def test_upload_follows_capture_and_mode_without_apriltags(directory, monkeypatch, german_ui):
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        capture = _select_by_label(user, "Aufnahmeart")
        mode = _select_by_label(user, "Passpunkte")
        assert capture.value == "drone_gps" and mode.value == "auto"
        await user.should_not_see(marker="apriltag-coords-upload")
        upload = _element(user, "control-points-upload")
        assert upload.props["accept"] == ".csv,.txt,.dat"
        assert upload.props["label"] == "Passpunkte hochladen (optional)"
        for kind in ("camera", "panorama_360", "drone_gps"):
            with user:
                capture.value = kind
                mode.value = "after_alignment"
            await user.should_see(marker="control-points-upload")
            await user.should_see(marker="control-points-crs")
        for field, inactive, active in ((mode, "none", "auto"), (capture, "scan", "drone_gps")):
            await _upload(user)
            with user:
                field.value = inactive
            await user.should_not_see(marker="control-points-upload")
            await user.should_not_see(marker="control-points-crs")
            with user:
                field.value = active
            await user.should_not_see(marker="control-points-summary")
        _fill_form(user, directory)
        user.find(marker="create-project").click()
        assert (directory / project_manager.PROJECT_FILENAME).is_file()
        assert not (directory / POINTS).exists()


@pytest.mark.anyio
@pytest.mark.parametrize("crs, name", [("EPSG:2056+5728", "survey.csv"), ("EPSG:2056", "survey.dat")])
async def test_drone_upload_preview_and_saved_points(directory, monkeypatch, crs, name):
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        _fill_form(user, directory)
        assert _element(user, "control-points-crs").value == "EPSG:2056+5728"
        _set(user, "control-points-crs", crs)
        await _upload(user, name=name)
        summary = _element(user, "control-points-summary").text
        assert name in summary and "13 points" in summary and "PP_1, PP_2, PP_3" in summary
        assert "PP_13" not in summary
        user.find(marker="create-project").click()
        assert state.active_project_directory == directory
    project = state.projects.load(directory)
    assert project["settings"]["control_points"]["crs"] == crs
    assert project["workflow"]["control_points_mode"] == "auto"
    assert _resolve_control_points_mode("auto", directory / "control_points") == "automatic"
    points = read_control_points(directory / POINTS)
    assert points["name"].tolist() == [f"PP_{n}" for n in range(1, 14)]
    assert points.iloc[0].tolist() == ["PP_1", 2700831.383, 1228352.950, 460.164, "pass"]


@pytest.mark.anyio
@pytest.mark.parametrize("action", ["empty", "remove", "invalid"])
async def test_optional_file_and_invalid_replacement(directory, monkeypatch, action):
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        _fill_form(user, directory)
        if action != "empty":
            await _upload(user)
            if action == "invalid":
                await _upload(user, "PP_bad,1,wrong,3\n", "broken.txt")
                await user.should_see("Point “PP_bad”, line 1")
                user.find(marker="create-project").click()
                assert not directory.exists()
                assert state.active_project_directory is None
            user.find(marker="control-points-remove").click()
            await user.should_not_see(marker="control-points-summary")
        user.find(marker="create-project").click()
        assert state.active_project_directory == directory
    assert not (directory / POINTS).exists()
    assert _resolve_control_points_mode("auto", directory / "control_points") == "none"


@pytest.mark.anyio
async def test_corrected_file_replaces_a_german_error(directory, monkeypatch, german_ui):
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        _fill_form(user, directory)
        await _upload(user, "PP_1,1,2,wrong\n", "broken.csv")
        await user.should_see("Punkt «PP_1», Zeile 1")
        await _upload(user, name="corrected.txt")
        await user.should_see("corrected.txt · 13 Punkte")
        user.find(marker="create-project").click()
        assert len(read_control_points(directory / POINTS)) == 13


@pytest.mark.anyio
async def test_late_upload_after_disabling_points_is_ignored(directory, monkeypatch):
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        _fill_form(user, directory)
        mode = _select_by_label(user, "Ground control points")
        upload = _element(user, "control-points-upload")
        with user:
            # Start and finish the request separately so the mode can change in between.
            upload._begin_upload_handlers[0]()
            user.find(marker="create-project").click()
            assert not directory.exists()
            mode.value = "none"
            mode.value = "auto"
            file = SmallFileUpload(name="late.csv", content_type="text/csv", _data=SURVEY.encode())
            await upload._upload_handlers[0](events.UploadEventArguments(sender=upload, client=upload.client, file=file))
        await user.should_not_see(marker="control-points-summary")
        user.find(marker="create-project").click()
        assert state.active_project_directory == directory
        assert not (directory / POINTS).exists()


@pytest.mark.anyio
async def test_write_failure_is_reported_before_project_is_published(directory, monkeypatch):
    def fail(*_):
        raise OSError("Disk full")

    monkeypatch.setattr(project_manager, "write_control_points", fail)
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        _fill_form(user, directory)
        await _upload(user)
        user.find(marker="create-project").click()
        await user.should_see("The project could not be saved. Disk full")
        assert state.active_project_directory is None
        assert state.projects.discover_projects() == []


def test_tags_and_points_share_a_crs_but_have_separate_files(directory, tmp_path):
    points, tags = tmp_path / "points.txt", tmp_path / "tags.csv"
    points.write_text(SURVEY, encoding="utf-8")
    tags.write_text("id,x,y,z\n1,2700831,1228352,460\n", encoding="utf-8")
    options = dict(control_points_csv=points, control_points_crs="EPSG:2056", apriltag_coordinates_csv=tags)
    with pytest.raises(project_manager.CoordinateSystemMismatch):
        state.projects.create_project("survey", str(tmp_path), apriltag_crs="EPSG:4979", **options)
    assert not directory.exists()
    state.projects.create_project("survey", str(tmp_path), apriltag_crs="EPSG:2056", **options)
    assert (directory / "control_points" / APRILTAG_CSV_NAME).is_file()
    assert (directory / POINTS).is_file()
    assert state.projects.load(directory)["settings"]["control_points"]["crs"] == "EPSG:2056"


def _workspace():
    home._render_project_workspace(state.active_project())


_workspace.__module__ = "tests.create_control_points_route"


@pytest.mark.anyio
@pytest.mark.parametrize("mode, condition, show", [
    ("auto", "new", True), ("after_alignment", "new", True), ("none", "new", False),
    ("auto", "loaded", False), ("after_alignment", "loaded", False), ("auto", "started", False),
    ("auto", "scan", False),
])
async def test_home_link_is_optional_and_only_before_first_start(
    directory, tmp_path, monkeypatch, german_ui, mode, condition, show,
):
    state.projects.create_project("survey", str(tmp_path), control_points_mode=mode)
    project = state.projects.load(directory)
    if condition == "loaded":
        (directory / POINTS).write_text(SURVEY, encoding="utf-8")
    if condition == "started":
        project["workflow"]["alignment"] = "completed"
    if condition == "scan":
        project["acquisition"]["type"] = "scan"
    state.projects.save(directory, project)
    calls = []
    monkeypatch.setattr(state.processing, "start_pipeline", calls.append)
    async with _page_user("/", _workspace, directory, monkeypatch) as user:
        hint = "Keine Passpunkte geladen"
        if show:
            link, = user.find(kind=ui.link, content=hint).elements
            assert link.props["href"] == "/control-points"
        else:
            await user.should_not_see(hint)
        if condition == "new":
            label = t("home.workspace.start_after_alignment" if mode == "after_alignment" else "home.workspace.start_automatic")
            user.find(kind=ui.button, content=label).click()
            assert calls == [directory]
