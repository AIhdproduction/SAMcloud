# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Pages of a laser scan project (sidebar, old links, protocol card), step names in texts, and the list of recent
projects on a phone. All projects are synthetic."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from conftest import use_language
from samcloud.app import i18n, layout
from samcloud.app.pages import control_points, home, sparse_cloud
from samcloud.app.state import state as app_state
from test_workflow_live_steps import _project, _save

GONE = {"/sparse", "/control-points"}


def _open(root: Path, *, scan: bool, workflow: dict | None = None) -> Path:
    stored = dict.fromkeys(("alignment", "control_points", "dense_cloud", "classification", "refinement", "export"), "not_started")
    directory, document = _project(root / ("scan" if scan else "photo"), {**stored, **(workflow or {})})
    document["acquisition"] = {"type": "scan", "scan": {"files": ["scan.e57"]}} if scan else {"type": "camera", "sources": {}}
    document["paths"] = {}
    _save(directory, document)
    return directory


def _home() -> None:
    home.render()


def _sparse() -> None:
    sparse_cloud.render()


def _control_points() -> None:
    control_points.render()


for _route in (_home, _sparse, _control_points):
    _route.__module__ = "tests.scan_pages_route"


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    use_language(monkeypatch, "en")
    monkeypatch.setattr(app_state.projects, "projects_directory", tmp_path)
    monkeypatch.setattr(home, "_render_recent_projects", lambda: None)
    return tmp_path


def _marked(user, marker: str) -> list:
    return [element for element in user.client.elements.values() if marker in element._markers]


@pytest.mark.anyio
async def test_switching_between_photo_and_scan_changes_the_sidebar_at_once(app: Path, monkeypatch) -> None:
    photo, scan = _open(app, scan=False), _open(app, scan=True)
    async with user_simulation(root=lambda: None) as user:
        ui.page("/")(_home)
        for directory, expected in ((photo, 1), (scan, 0), (photo, 1)):
            monkeypatch.setattr(app_state, "active_project_directory", directory)
            await user.open("/")
            assert [len(_marked(user, f"nav-{path[1:]}")) for path in sorted(GONE)] == [expected, expected]
            assert len(_marked(user, "nav-dense")) == len(_marked(user, "nav-targets")) == 1


def test_only_the_two_pages_go() -> None:
    paths = [[path for _, path, _ in layout._visible_navigation(True, scan=scan)] for scan in (False, True)]
    assert set(paths[0]) - set(paths[1]) == GONE and paths[1] == [path for path in paths[0] if path not in GONE]


@pytest.mark.anyio
@pytest.mark.parametrize("language, words", [("en", "Laser scans do not need this page"), ("de", "braucht es bei Laserscans nicht")])
@pytest.mark.parametrize("path, route", [("/sparse", _sparse), ("/control-points", _control_points)])
async def test_an_old_link_of_a_scan_leads_to_the_overview(app: Path, monkeypatch, path, route, language, words) -> None:
    use_language(monkeypatch, language)
    monkeypatch.setattr(layout, "_REDIRECT_SECONDS", 0.3)
    monkeypatch.setattr(app_state, "active_project_directory", _open(app, scan=True))
    async with user_simulation(root=lambda: None) as user:
        ui.page("/")(_home)
        ui.page(path)(route)
        await user.open(path)
        await user.should_see(words)
        assert not _marked(user, "protocol-card")
        await user.should_see(marker="protocol-card", retries=20)  # the overview has opened by itself


@pytest.mark.anyio
async def test_the_protocol_card_is_there_once(app: Path, monkeypatch) -> None:
    async with user_simulation(root=lambda: None) as user:
        ui.page("/")(_home)
        ui.page("/control-points")(_control_points)
        for scan, path, cards in ((True, "/", 1), (False, "/", 0), (False, "/control-points", 1)):
            monkeypatch.setattr(app_state, "active_project_directory", _open(app, scan=scan))
            await user.open(path)
            assert len(_marked(user, "protocol-card")) == cards
            assert len(_marked(user, "protocol-hint")) == (0 if scan else cards)


@pytest.mark.anyio
async def test_the_protocol_button_wakes_up_when_the_cloud_is_ready(app: Path, monkeypatch) -> None:
    import asyncio

    directory = _open(app, scan=True)
    monkeypatch.setattr(app_state, "active_project_directory", directory)
    async with user_simulation(root=lambda: None) as user:
        ui.page("/")(_home)
        await user.open("/")
        assert _marked(user, "protocol-button")[0].props.get("disable")
        cloud = directory / "products" / "classified" / "classified.ply"
        cloud.parent.mkdir(parents=True)
        cloud.write_bytes(b"ply")
        await asyncio.sleep(2.5)
        assert not _marked(user, "protocol-button")[0].props.get("disable")


@pytest.mark.parametrize("language", ["de", "en"])
def test_no_text_names_the_number_of_a_workflow_step(language: str) -> None:
    """The number depends on the project (Gaussian splat, scan); only the guide for the cloud storage counts its own steps."""
    found = {key for key, text in i18n.catalogue(language).items() if re.search(r"\b(schritte?|steps?) \d", str(text), re.I)}
    assert {key for key in found if not key.startswith("share.")} == set()
    assert not found & {"share.unavailable", "share.unavailable_scan"}


CHROME = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_recent_projects_do_not_overlap_on_a_phone(tmp_path: Path) -> None:
    """The real rules of the page around one row, measured in a browser; the Quasar and Tailwind classes are written out."""
    from share_browser import browse

    base = ("*{box-sizing:border-box;margin:0}.row{display:flex;flex-wrap:wrap;align-items:center}.no-wrap{flex-wrap:nowrap}"
            ".column{display:flex;flex-direction:column;align-items:flex-start}.flex-1{flex:1 1 0%}.w-full{width:100%}"
            ".whitespace-nowrap{white-space:nowrap}.q-mr-md{margin-right:16px}.i{width:24px;height:24px}")
    row = ('<div class="row sam-project-row w-full items-center no-wrap"><i class="i q-mr-md"></i>'
           '<div class="column sam-project-text gap-0 flex-1" style="min-width:0"><div class="p sam-project-name">scan_mit_einem_sehr_langen_namen_2026</div>'
           '<div class="p sam-project-path">D:\\Projekte\\ein_langer_ordner\\scan_mit_einem_sehr_langen_namen_2026</div></div>'
           '<div class="p sam-project-date whitespace-nowrap">Erstellt 26.12.2026 17:43</div><button class="p q-btn">Öffnen</button></div>')
    (tmp_path / "index.html").write_text(
        f'<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><style>{base}</style>{layout._STYLE}'
        f'<div style="width:100%;padding:0 18px 0 76px">{row}</div>', encoding="utf-8")
    measure = """(() => { const r = [...document.querySelectorAll('.p')].map(e => { const g = document.createRange(); g.selectNodeContents(e);
        const b = g.getBoundingClientRect(), o = e.getBoundingClientRect(); return [Math.min(b.left, o.right), b.top, Math.min(b.right, o.right), b.bottom]; });
        const hit = []; r.forEach((a, i) => r.slice(i + 1).forEach((b, j) => { if (Math.min(a[2], b[2]) - Math.max(a[0], b[0]) > 1
        && Math.min(a[3], b[3]) - Math.max(a[1], b[1]) > 1) hit.push([i, i + 1 + j]); }));
        return {hit, wide: Math.max(...r.map(a => a[2])) > innerWidth}; })()"""
    with browse(tmp_path, tmp_path.parent / f"{tmp_path.name}_chrome") as page:
        for width in (390, 1440):
            page.open("index.html", width, 800, phone=width == 390)
            page.wait("document.querySelectorAll('.p').length === 4 && innerWidth === " + str(width))
            assert page.js(measure) == {"hit": [], "wide": False}, width
