# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Unusable point files are refused with a text that names the place; the import in the settings of a scan."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import use_language
from samcloud.app import i18n
from samcloud.app.pages import control_points as page, settings as settings_page
from samcloud.app.state import state as app_state
from samcloud.control_points.repository import read_control_points, set_control_point_role
from samcloud.engine import pipeline
from samcloud.report.availability import protocol_availability
from scan_fixtures import write_tls
from test_apriltag_gui import _element, _page_user
from test_scan_project import _create

HEAD = "name,x,y,z\n"
GOOD = HEAD + "P1,2600000,1200000,400\n"
BAD = [
    (GOOD + "\nP2,,1200000,400\n", "coordinate", {"point": "P2", "line": 4, "column": "x", "value": ""}),
    (GOOD + "P2,2600000,nan,400\n", "coordinate", {"point": "P2", "line": 3, "column": "y", "value": "nan"}),
    (GOOD + "P2,2600000,1200000,inf\n", "coordinate", {"point": "P2", "line": 3, "column": "z", "value": "inf"}),
    (GOOD + "P2,2600000,1200000\n", "coordinate", {"point": "P2", "line": 3, "column": "z", "value": ""}),
    ("name;x;y;z\nP 1;12a,5;2;3\n", "coordinate", {"point": "P 1", "line": 2, "column": "x", "value": "12a,5"}),
    ("P1;abc;1200000;400\n", "coordinate", {"point": "P1", "line": 1, "column": "x", "value": "abc"}),
    ("P1;2600000;;400\n", "coordinate", {"point": "P1", "line": 1, "column": "y", "value": ""}),
    ("name,x,y,z,x\nP1,1,2,3,4\n", "duplicate_columns", {"columns": "x"}),
    ("name;foo\nP1;1\n", "missing_columns", {"columns": "x, y, z"}),
    ("Punkt;E;N;H\nP1;1;2;3\n", "missing_columns", {"columns": "name, x, y, z"}),
    ("P1 1 2\n", "missing_columns", {"columns": "name, x, y, z"}),
    ("", "empty", {}), ("\n \n", "empty", {}), (HEAD, "empty", {}),
    (HEAD + "P1,1,2,3,4\n", "too_many_values", {"point": "P1", "line": 2}),
    ("name,x,y,z,role\nP1,1,2,3,maybe\n", "role", {"point": "P1", "line": 2, "value": "maybe"}),
    ("name,x,y,z\nB\u00fcro,1,2,3\n".encode("latin-1"), "encoding", {}),
]


def _write(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    return path


@pytest.mark.parametrize("content, key, params", BAD)
def test_an_unusable_file_names_the_place_in_both_languages(tmp_path: Path, monkeypatch, content, key, params) -> None:
    from samcloud.app.control_point_text import control_point_error_text

    with pytest.raises(ValueError) as caught:
        read_control_points(_write(tmp_path / "points.csv", content))
    assert (caught.value.key, caught.value.params) == (key, params)
    texts = []
    for language in ("de", "en"):
        use_language(monkeypatch, language)
        texts.append(control_point_error_text(caught.value))
        assert all(str(value) in texts[-1] for value in params.values()) and "file_error" not in texts[-1]
    assert texts[0] != texts[1] == str(caught.value)


def test_every_error_has_its_texts() -> None:
    from samcloud.control_points.repository import FILE_ERRORS

    for language in ("de", "en"):
        texts = {key.rpartition(".")[2]: text for key, text in i18n.catalogue(language).items() if key.startswith("control_points.file_error.")}
        assert texts.keys() == FILE_ERRORS.keys() and (language == "de" or texts == FILE_ERRORS)


@pytest.mark.parametrize("content", [
    "name,x,y,z,role,note,note\nP1,1,2,3,,a,b\nCP2,1.5,2,3,pass,a,b\n", "P1 2'600'000,5 1200000 4 extra\nP2 1 2 3\n",
    "name;x;y;z;role\nP1;1;2;3\nCP2;1;2;3;passpunkt\n", "X;1;2;3\nZ;1;2;3\n"])
def test_harmless_differences_stay_readable(tmp_path: Path, content: str) -> None:
    table = read_control_points(_write(tmp_path / "points.csv", content))
    assert len(table) == 2 and list(table["role"]) == ["pass", "pass"]


def test_a_role_change_of_an_unusable_file_writes_nothing(tmp_path: Path) -> None:
    path = _write(tmp_path / "points.csv", GOOD + "P2,,1,2\n")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        set_control_point_role(path, "P1", "control")
    assert path.read_bytes() == before


def test_a_run_with_control_points_stops_before_the_work(tmp_path: Path, monkeypatch) -> None:
    import sys

    _write(tmp_path / "control_points" / "control_points.csv", GOOD + "P2,,1,2\n")
    monkeypatch.setattr(pipeline, "resolve_input_images", lambda *_a, **_k: pytest.fail("work began"))
    monkeypatch.setattr(sys, "argv", ["pipeline", "--capture-type", "camera", "--images", str(tmp_path), "--outdir",
                                      str(tmp_path / "products"), "--control-points-mode", "automatic"])
    with pytest.raises(SystemExit, match="P2.*line 3"):
        pipeline.main()


# --------------------------------------------------------------------------- pages


def _settings_route() -> None:
    settings_page.render()


def _points_route() -> None:
    page.render()


_settings_route.__module__ = _points_route.__module__ = "tests.control_point_file_route"


@pytest.fixture
def scan(tmp_path: Path) -> Path:
    return _create(tmp_path, [write_tls(tmp_path / "site.e57")])[1]


async def _upload(user, text: str) -> None:
    async def save(path: Path) -> None:
        _write(Path(path), text)

    with user:
        await _element(user, "scan-points-upload")._upload_handlers[0](SimpleNamespace(file=SimpleNamespace(name="survey.csv", save=save)))
    await asyncio.sleep(.2)


@pytest.mark.anyio
async def test_the_page_of_a_photo_project_shows_what_is_wrong(tmp_path: Path, monkeypatch) -> None:
    from samcloud.core.project_manager import ProjectManager

    use_language(monkeypatch, "de")
    _write(tmp_path / "images" / "a.jpg", b"x")
    project = ProjectManager(tmp_path / "projects").create_project("photo", str(tmp_path / "images"), capture_type="camera")
    _write(project / "control_points" / "control_points.csv", GOOD + "P2,,1,2\n")
    async with _page_user("/control-points", _points_route, project, monkeypatch) as user:
        await user.should_see("Punkt «P2», Zeile 3")
        await user.should_see("Punktdatei importieren")


@pytest.mark.anyio
@pytest.mark.parametrize("language, looks, button", [
    ("de", "Das sieht nach WGS84 oder LV03 aus", "«Automatische Verarbeitung starten»"),
    ("en", "This looks like WGS84 or LV03", "“Start automatic processing”")])
async def test_foreign_coordinates_warn_and_the_message_names_the_button(scan: Path, monkeypatch, language, looks, button) -> None:
    use_language(monkeypatch, language)
    target = scan / "control_points" / "control_points.csv"
    async with _page_user("/settings", _settings_route, scan, monkeypatch) as user:
        await _upload(user, GOOD + "P2,,1200000,400\n")
        assert any("P2" in message and "3" in message for message in user.notify.messages)
        await _upload(user, HEAD + "P1,2480000,1070000,1\nP2,2840000,1300000,1\n")
        await user.should_not_see(looks)
        await _upload(user, HEAD + "P1,2600000,1200000,1\nOld,600000,200000,1\nGps,8.3,47.05,1\n")
        await user.should_see(looks)
        assert "Old, Gps" in _element(user, "scan-points-not-lv95").text
        assert not target.exists()
        user.find(marker="scan-points-save").click()
        await asyncio.sleep(.3)
        assert len(read_control_points(target)) == 3
        assert button in user.notify.messages[-1]
        await user.should_see(looks)


def test_the_message_names_the_button_of_a_finished_scan(scan: Path, monkeypatch) -> None:
    from samcloud.app.components import scan_control_points

    use_language(monkeypatch, "en")
    monkeypatch.setattr(scan_control_points, "shown_workflow", lambda *_a: {"classification": "completed"})
    assert scan_control_points._run_button(scan) is None
    monkeypatch.setattr(scan_control_points, "reclassification_available", lambda _directory: True)
    assert scan_control_points._run_button(scan) == "Recompute classification (SAM3)"


@pytest.mark.anyio
async def test_no_import_during_a_run(scan: Path, monkeypatch) -> None:
    use_language(monkeypatch, "en")
    busy = [False]
    monkeypatch.setattr(app_state.processing, "is_running", lambda _directory: busy[0])
    async with _page_user("/settings", _settings_route, scan, monkeypatch) as user:
        await _upload(user, GOOD)
        busy[0] = True
        user.find(marker="scan-points-save").click()  # before the page noticed the run
        await asyncio.sleep(2.6)
        await user.should_see(marker="scan-points-locked")
        assert not _element(user, "scan-points-upload").enabled and not _element(user, "scan-points-save").enabled
        await _upload(user, GOOD)
        assert not (scan / "control_points" / "control_points.csv").exists()
        busy[0] = False
        await asyncio.sleep(2.3)
        assert _element(user, "scan-points-upload").enabled


def test_imported_points_do_not_lock_the_protocol_of_a_scan(scan: Path) -> None:
    _write(scan / "products" / "classified" / "classified.ply", b"ply")
    _write(scan / "control_points" / "control_points.csv", GOOD)
    assert protocol_availability(scan).enabled
