# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Splat in shares (alone and in the project) and the common look of all share pages."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import threading
from pathlib import Path
from typing import Any

import ezdxf
import pytest
import yaml

from samcloud.app import i18n
from samcloud.core.project_manager import ProjectManager
from samcloud.share import export, job, project
from samcloud.share import splat as splat_share
from samcloud.share import ui as share_ui
from samcloud.share.providers import LocalProvider
from samcloud.splat.meta import load_splat_meta
from samcloud.splat.settings import write_splat_settings
from share_browser import CHROME, browse
from test_apriltag_gui import _element, _page_user
from test_share_export import make_project
from test_share_project import _fake_converter
from test_share_project_ui import _complete_project, _markers

SHARE = Path(export.__file__).parent
PAGES = sorted(SHARE.glob("*_template/*.html"))
REPOSITORY = "https://github.com/AIhdproduction/SAMcloud"


def add_splat(directory: Path, sizes: dict[str, int]) -> Path:
    folder = directory / "products" / "splat"
    write_splat_settings(directory, enabled=True)
    (folder / "web").mkdir(parents=True)
    (folder / "scene").mkdir()
    (folder / "scene" / "photo.jpg").write_bytes(b"private")
    for key, size in sizes.items():
        (folder / "web" / f"{key}.spz").write_bytes(b"s" * size)
    meta = {"schema": 1, "quality": "fine", "created_at": "2026-12-25T10:00:00+00:00", "environment": "indoor",
            "files": {key: {"path": f"web/{key}.spz", "bytes": size, "splats": size // 2, "sh_degree": 1, "source": "D:/private/run"} for key, size in sizes.items()},
            "default_file": next(iter(sizes)), "up": [0, 0, 1], "coordinates": "same local frame as the point cloud viewer",
            "bounds": {"min": [0, 0, 0], "max": [5, 4, 3]}, "eye_height_m": 1.6, "ground": [[1, 1, 0, 0]], "units_per_metre": 1.0, "aerial": False,
            "start_views": [{"position": [1, 1, 1.6], "look_at": [3, 1, 1.6], "label_de": "Standort 1", "label_en": "Viewpoint 1", "image": "D:/private/a.jpg"}],
            "floors": [{"z": 0.0, "label_de": "EG", "label_en": "Ground floor"}],
            "timings_s": {"train": 5}, "total_s": 5, "metrics": {"psnr": 30}, "trainer": {"name": "x", "path": "C:/tools/x/y"}, "notes": ["D:/private/x"], "pid": 7}
    (folder / "splat_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


def _share(directory: Path, root: Path, *, limit: int | None = None, **options: Any) -> tuple[dict[str, Any] | None, Path]:
    provider = LocalProvider(root / "site")
    provider.max_file_bytes = limit
    result = job.ShareJob(directory, provider=provider, project_manager=ProjectManager(root / "projects"), config={"max_points": 200}, **options).run()
    return result, root / "site"


def test_splat_alone_contains_only_viewer_file_and_reduced_meta(tmp_path: Path) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    assert not splat_share.splat_share_available(directory)
    add_splat(directory, {"fine": 900, "compact": 300})
    result, site = _share(directory, tmp_path, kind=job.SPLAT)
    assert result and result["splat"] == {"file": "compact", "size_mb": 0.0, "splats": 150, "fallback": False, "files": {"compact": 0.0}} and result["points"] == 150
    root = site / result["share_id"]
    assert sorted(path.name for path in (root / "data").rglob("*") if path.is_file()) == ["compact.spz", "share.json", "splat_meta.json"]
    assert not list(root.rglob("*.jpg"))
    for path in splat_share.SPLAT_VIEWER.rglob("*"):
        if path.is_file():
            assert (root / "viewer" / path.relative_to(splat_share.SPLAT_VIEWER)).read_bytes() == path.read_bytes(), "the viewer is copied unchanged"
    text = (root / "data" / "splat_meta.json").read_text(encoding="utf-8")
    meta = json.loads(text)
    assert "private" not in text and "tools" not in text
    assert not {"timings_s", "total_s", "metrics", "trainer", "notes", "pid", "created_at"} & set(meta)
    assert meta["files"] == {"compact": {"path": "web/compact.spz", "bytes": 300, "splats": 150, "sh_degree": 1}} and meta["default_file"] == "compact"
    assert meta["ground"] == [[1, 1, 0, 0]] and meta["units_per_metre"] == 1.0 and meta["aerial"] is False
    assert set(meta["start_views"][0]) == {"position", "look_at", "label_de", "label_en"} and meta["floors"][0]["label_en"] == "Ground floor"
    assert job.get_share(directory, kind=job.SPLAT)["url"] == result["url"] and job.get_share(directory) is None
    assert job.delete_share(directory, kind=job.SPLAT, provider=LocalProvider(site), project_manager=ProjectManager(tmp_path / "projects"), config={})
    assert not root.exists() and job.get_share(directory, kind=job.SPLAT) is None


def test_recipients_are_told_when_the_splat_is_not_for_commercial_use(tmp_path: Path) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    folder = add_splat(directory, {"compact": 300})
    meta = json.loads((folder / "splat_meta.json").read_text(encoding="utf-8"))
    for commercial in (False, True):
        licence = {"commercial": commercial, "parts": [{"part": "trainer", "name": "a", "licence": "b", "commercial": commercial}]}
        (folder / "splat_meta.json").write_text(json.dumps({**meta, "licence": licence}), encoding="utf-8")
        target = tmp_path / str(commercial)
        splat_share.add_splat(directory, target, "compact")
        assert json.loads((target / "data" / "share.json").read_text(encoding="utf-8"))["non_commercial"] is not commercial


def test_size_limit_falls_back_to_compact_or_stops_with_a_reason(tmp_path: Path) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    add_splat(directory, {"fine": 900, "compact": 300})
    result, _site = _share(directory, tmp_path, kind=job.SPLAT, splat="fine")
    assert result["splat"]["file"] == "fine" and not result["splat"]["fallback"]
    result, _site = _share(directory, tmp_path, kind=job.SPLAT, splat="fine", limit=500)
    assert result["splat"]["file"] == "compact" and result["splat"]["fallback"] is True
    result, _site = _share(directory, tmp_path, kind=job.SPLAT, splat="fine", limit=100)
    progress = job.read_progress(directory, kind=job.SPLAT)
    assert result is None and progress["state"] == "error" and "too large" in progress["error"]


def test_several_files_are_shared_and_only_those_that_are_too_large_stay_out(tmp_path: Path) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    add_splat(directory, {"rooms": 800_000, "fine": 900_000, "compact": 300_000})
    result, site = _share(directory, tmp_path, kind=job.SPLAT, splat=["fine", "compact"])
    assert result["splat"] == {"file": "fine", "size_mb": 1.2, "splats": 450_000, "fallback": False, "files": {"compact": 0.3, "fine": 0.9}}
    data = site / result["share_id"] / "data"
    meta = json.loads((data / "splat_meta.json").read_text(encoding="utf-8"))
    assert set(meta["files"]) == {"compact", "fine"} and meta["default_file"] == "fine", "a computer starts with the fine file"
    assert sorted(path.name for path in (data / "web").iterdir()) == ["compact.spz", "fine.spz"]
    assert "private" not in (data / "splat_meta.json").read_text(encoding="utf-8")
    assert json.loads((data / "share.json").read_text(encoding="utf-8"))["splats"] == 0
    result, _site = _share(directory, tmp_path, kind=job.SPLAT, splat=["compact", "fine", "rooms"], limit=850_000)
    assert result["splat"]["files"] == {"compact": 0.3, "rooms": 0.8} and result["splat"]["fallback"] is True
    assert job.get_share(directory, kind=job.SPLAT)["splat"] == result["splat"], "the project file keeps the choice"
    result, _site = _share(directory, tmp_path, kind=job.SPLAT, splat=["compact", "rooms"])
    assert result["splat"]["file"] == "rooms" and result["splat"]["fallback"] is False


def test_a_splat_that_is_switched_off_is_not_shared(tmp_path: Path) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    add_splat(directory, {"compact": 300})
    assert splat_share.splat_share_available(directory)
    write_splat_settings(directory, enabled=False)
    assert not splat_share.splat_share_available(directory) and splat_share.file_sizes(directory) == {}
    with pytest.raises(RuntimeError):
        splat_share.add_splat(directory, tmp_path / "package", "compact")
    assert not (tmp_path / "package").exists()


def test_r2_limit_is_what_extending_a_link_can_copy() -> None:
    from samcloud.share.providers.cloudflare_r2 import CloudflareR2Provider

    assert CloudflareR2Provider.max_file_bytes == 5 * 1024**3 and LocalProvider.max_file_bytes is None


def test_ply_header_with_a_local_path_is_reported(tmp_path: Path) -> None:
    (tmp_path / "a.ply").write_bytes(b"ply\ncomment D:/private/run/x\nend_header\n\x00\xff")
    (tmp_path / "b.ply").write_bytes(b"ply\ncomment filter 0.1\nend_header\nD:/private/run/x")
    (tmp_path / "logo.png").write_bytes(b"other picture")
    assert export.scan_package(tmp_path) == ["absolute path: a.ply", "image file: logo.png"]


@pytest.mark.parametrize("chosen", [None, "fine", ["compact", "fine"]])
def test_project_share_with_and_without_splat(tmp_path: Path, chosen: str | list[str] | None) -> None:
    directory = make_project(tmp_path, "demo", points=400)
    (directory / "products" / "dxf" / "export").mkdir(parents=True)
    drawing = ezdxf.new()
    drawing.modelspace().add_line((0, 0), (1, 1))
    drawing.saveas(directory / "products" / "dxf" / "export" / "demo_Site_clean.dxf")
    add_splat(directory, {"fine": 900, "compact": 300})
    package = tmp_path / "out" / "package"
    kind = job.share_kind(job.PROJECT, splat=chosen)
    result = kind.build(directory, package, config={"octree_encoding": "BROTLI"}, progress_for_phase=lambda index: (lambda fraction, message="": None),
                        check=lambda: None, max_points=200, converter=_fake_converter(tmp_path))
    views = json.loads((package / "data" / "project.json").read_text(encoding="utf-8"))["views"]
    assert (package / "splat").exists() is bool(chosen) and views == (["dxf", "pc", "splat"] if chosen else ["dxf", "pc"]) and ("splat" in result) is bool(chosen)
    if chosen:
        assert (package / "splat" / "data" / "web" / "fine.spz").is_file() and len(list(package.rglob("compact.spz"))) == (chosen != "fine")
        page = (package / "splat" / "index.html").read_text(encoding="utf-8")
        assert '../js/register.js" data-root="../" data-view="splat"' in page and "../css/register.css" in page


# look ------------------------------------------------------------------------------------------------------------------

def test_every_page_uses_the_common_header_and_stylesheet() -> None:
    assert len(PAGES) == 5
    for page in PAGES:
        html = page.read_text(encoding="utf-8")
        assert "css/samcloud.css" in html and "js/header.js" in html and "data-share-footer" in html, page.name
        assert html.index("js/language.js") < html.index("js/header.js")
        assert "data-share-header" in html or "js/register.js" in html, page.name
    header = (SHARE / "viewer_template/js/header.js").read_text(encoding="utf-8")
    assert f'"{REPOSITORY}"' in header and 'rel = "noopener"' in header and "aria-label" in header
    assert "SAMHeader.github()" in (SHARE / "project_template/js/register.js").read_text(encoding="utf-8")


def test_colours_and_logo_are_those_of_the_app() -> None:
    from samcloud.app import layout

    css = (SHARE / "viewer_template/css/samcloud.css").read_text(encoding="utf-8")
    app = dict(re.findall(r"(--sam-[\w-]+):\s*([^;]+);", layout._STYLE))
    own = dict(re.findall(r"(--sam-[\w-]+):\s*([^;]+);", css))
    shared = set(app) & set(own)
    assert {"--sam-bg", "--sam-panel", "--sam-line", "--sam-text", "--sam-muted", "--sam-accent"} <= shared
    assert {name: own[name] for name in shared} == {name: app[name] for name in shared}
    viewer = (SHARE.parent / "app" / "potree_viewer.py").read_text(encoding="utf-8")
    for name, value in re.findall(r"(--view-[\w-]+):\s*([^;]+);", css):
        assert value in viewer, name
    assert (SHARE / "viewer_template" / export.LOGO_FILE).read_bytes() == (export.PROJECT_ROOT / "assets" / "samcloud-logo-96.png").read_bytes()


@pytest.mark.skipif(not CHROME.is_file() or importlib.util.find_spec("websockets") is None, reason="Chrome or websockets missing")
def test_header_in_the_browser_and_language_reaches_the_viewer(tmp_path: Path) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    add_splat(directory, {"compact": 300})
    package = tmp_path / "package"
    splat_share.build_splat_package(directory, package, config={}, progress_for_phase=lambda index: (lambda fraction, message="": None), check=lambda: None)
    with browse(package, tmp_path / "chrome") as page:
        page.open("index.html", 375, 740, phone=True)
        page.wait("document.querySelector('#project-name').textContent === 'Testprojekt Muster'")
        inner = "document.querySelector('#splat-frame').contentDocument"
        page.wait(f"{inner}.body.classList.contains('is-embedded')")
        assert page.js("(() => { const a = document.querySelector('.sam-github'); return [a.href, a.target, a.rel, a.getAttribute('aria-label')]; })()") == [
            REPOSITORY, "_blank", "noopener", "SAMcloud on GitHub (new tab)"]
        assert page.js("document.documentElement.scrollWidth <= innerWidth && document.querySelector('.sam-bar').scrollWidth <= innerWidth")
        assert page.js("document.querySelector('.sam-brand img').complete && document.querySelector('.sam-brand img').naturalWidth") == 96
        page.tap(".language-switch button[lang=de]")
        page.wait(f"{inner}.documentElement.lang === 'de' && document.documentElement.lang === 'de'")
        note = "(() => { const n = document.querySelector('#licence-note'); return n.offsetHeight > 0 ? n.textContent : ''; })()"
        assert page.js(note).startswith("Nicht kommerziell nutzbar")
        page.tap(".language-switch button[lang=en]")
        assert page.js(note).startswith("Not for commercial use")
        share = package / "data" / "share.json"  # a splat whose parts all allow it: no warning
        share.write_text(share.read_text(encoding="utf-8").replace('"non_commercial":true', '"non_commercial":false'), encoding="utf-8")
        page.open("index.html", 375, 740, phone=True)
        page.wait("document.querySelector('#project-name').textContent === 'Testprojekt Muster'")
        assert page.js(note) == ""
        assert not [url for url in page.requests if not url.startswith((page.origin, "data:", "blob:"))]


# dialog ----------------------------------------------------------------------------------------------------------------

def _route(content: Any) -> Any:
    def route() -> None:
        content()
    route.__module__ = "tests.share_splat_route"
    return route


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(share_ui, "needs_credentials", lambda: False)
    monkeypatch.setattr(share_ui, "estimate", lambda _directory: {"total": 0, "selected": 0, "size_mb": 0.0})
    monkeypatch.setattr(share_ui.share_manager, "start", lambda _directory, **options: calls.append(options))
    return calls


@pytest.mark.anyio
async def test_splat_button_opens_its_own_dialog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[dict[str, Any]]) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    route = _route(lambda: share_ui.render_splat_share_button(directory, None))
    async with _page_user("/", route, directory, monkeypatch) as user:
        assert _markers(user, "splat-share-button") == 0
    add_splat(directory, {"fine": 90_000_000, "compact": 30_000_000})
    async with _page_user("/", route, directory, monkeypatch) as user:
        user.find(marker="splat-share-button").click()
        await user.should_see("Share splat via QR code")
        compact, fine, total = (_element(user, f"share-splat-{name}") for name in ("compact", "fine", "total"))
        assert compact.value is fine.value is True and (compact.text, fine.text) == ("Compact (30 MB)", "Fine (90 MB)")
        assert total.text == "Splat in total: 120 MB" and _markers(user, "share-photos") == 0
        with user:
            compact.value = fine.value = False
        assert not _element(user, "share-start").enabled and total.text == "Choose at least one file."
        with user:
            fine.value = True
        assert _element(user, "share-start").enabled and total.text == "Splat in total: 90 MB"
        user.find(marker="share-start").click()
        await user.should_see("is not pixelated")
        assert not started
        user.find(marker="share-confirm-yes").click()
        await user.should_see(marker="share-dialog")
    assert started == [{"kind": job.SPLAT, "splat": ["fine"]}]


@pytest.mark.anyio
async def test_files_too_large_for_the_storage_are_locked_with_the_reason(tmp_path, monkeypatch, started) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    add_splat(directory, {"rooms": 80_000_000, "fine": 90_000_000, "compact": 30_000_000})
    monkeypatch.setattr(share_ui, "max_file_bytes", lambda _name: 85_000_000)
    async with _page_user("/", _route(lambda: share_ui.ShareDialog(directory, kind=job.SPLAT).open()), directory, monkeypatch) as user:
        await user.should_see(marker="share-splat-fine-locked")
        fine, compact, rooms = (_element(user, f"share-splat-{key}") for key in ("fine", "compact", "rooms"))
        assert not fine.enabled and fine.value is False and "at most 85 MB" in _element(user, "share-splat-fine-locked").text
        assert compact.enabled and compact.value and rooms.enabled and not rooms.value and _markers(user, "share-splat-rooms-locked") == 0
        with user:
            rooms.value = True
        assert _element(user, "share-splat-total").text == "Splat in total: 110 MB"
        user.find(marker="share-start").click()
        await user.should_see(marker="share-confirm-yes")
        user.find(marker="share-confirm-yes").click()
        await user.should_see(marker="share-dialog")
    assert started == [{"kind": job.SPLAT, "splat": ["compact", "rooms"]}]


def test_the_limit_is_known_without_credentials() -> None:
    from samcloud.share.providers import max_file_bytes

    assert max_file_bytes("cloudflare_r2") == 5 * 1024**3 and max_file_bytes("local") is None


@pytest.mark.anyio
@pytest.mark.parametrize("include", [True, False])
async def test_project_dialog_offers_the_splat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[dict[str, Any]], include: bool) -> None:
    directory = _complete_project(tmp_path)
    add_splat(directory, {"fine": 900, "compact": 300})
    path = directory / "project.samcloud.yml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["settings"].update(project_share_confirmed=True, project_share_photos_confirmed=True)  # consent of an earlier share
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    async with _page_user("/", _route(lambda: share_ui.ShareDialog(directory, kind=job.PROJECT).open()), directory, monkeypatch) as user:
        await user.should_see(marker="share-splat")
        boxes = [_element(user, f"share-splat-{key}") for key in ("compact", "fine")]
        assert all(box.value for box in boxes)
        if not include:
            with user:
                for box in boxes:
                    box.value = False
            assert _element(user, "share-splat-total").text == "Without splat" and _element(user, "share-start").enabled
        user.find(marker="share-start").click()
        if include:
            await user.should_see(marker="share-confirm-splat")
            assert not started
            user.find(marker="share-confirm-yes").click()
            await user.should_see(marker="share-dialog")
    assert started == [{"kind": job.PROJECT, "photos": True, **({"splat": ["compact", "fine"]} if include else {})}]


@pytest.mark.anyio
@pytest.mark.parametrize("several", [False, True])
async def test_result_names_the_shared_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[dict[str, Any]], several: bool) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    add_splat(directory, {"rooms": 800, "fine": 900, "compact": 300})
    path = directory / "project.samcloud.yml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["splat_share"] = {"url": "https://example.test/s", "share_id": "s", "provider": "local", "points": 150, "size_mb": 3.0,
                               "splat": {"file": "compact", "size_mb": 30.1, "splats": 150, "fallback": True,
                                         **({"files": {"compact": 30.1, "rooms": 80.2}} if several else {})}}  # one file: a link from before the choice
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    async with _page_user("/", _route(lambda: share_ui.ShareDialog(directory, kind=job.SPLAT).open()), directory, monkeypatch) as user:
        await user.should_see("150 splats, 3.0 MB")
        assert _element(user, "share-splat-result").text == ("Compact (30 MB) · Per room (80 MB)" if several else "Compact (30 MB)")
        assert [_element(user, f"share-splat-{key}").value for key in ("compact", "fine", "rooms")] == [True, False, several], "nothing more than before without being asked"
        assert "was not shared because it is larger" in _element(user, "share-splat-fallback").text


@pytest.mark.anyio
@pytest.mark.parametrize("splat, expected", [(None, []), ({"file": "fine", "size_mb": 90.0, "splats": 1, "fallback": False}, ["fine"]),
                                             ({"file": "rooms", "size_mb": 80.0, "splats": 1, "fallback": False}, [])])
async def test_a_project_share_made_again_holds_no_more_than_before(tmp_path, monkeypatch, started, splat, expected) -> None:
    directory = _complete_project(tmp_path)
    add_splat(directory, {"fine": 900, "compact": 300})  # "rooms" is gone since
    assert share_ui.ShareDialog(directory, kind=job.PROJECT).splats == ["compact", "fine"], "the first share"
    path = directory / "project.samcloud.yml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["project_share"] = {"url": "https://example.test/p", "share_id": "p", "provider": "local", "points": 1, "size_mb": 3.0, **({"splat": splat} if splat else {})}
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    assert share_ui.ShareDialog(directory, kind=job.PROJECT).splats == expected


def test_dialog_texts_exist_in_both_languages() -> None:
    german, english = (i18n.catalogue(language) for language in export.LANGUAGES)
    keys = {key for key in english if key.startswith("share.splat.")}
    assert len(keys) > 12 and keys == {key for key in german if key.startswith("share.splat.")}


# links never get lost --------------------------------------------------------------------------------------------------

def _link(directory: Path, site: Path, kind: job.ShareKind, share_id: str, **values: Any) -> Path:
    """A link that is online in the local store and known to the project."""
    package = site / share_id
    package.mkdir(parents=True)
    (package / "index.html").write_text("x", encoding="utf-8")
    path = directory / "project.samcloud.yml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document[kind.key] = {"url": f"https://example.test/{share_id}", "share_id": share_id, "provider": "local", "points": 1, "size_mb": 1.0, **values}
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return package


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    site = tmp_path / "site"
    monkeypatch.setattr(job, "get_provider", lambda *_args, **_options: LocalProvider(site))
    return site


@pytest.mark.anyio
@pytest.mark.parametrize("state", ["switched_off", "result_missing"])
async def test_splat_link_stays_visible_and_can_be_deleted_without_the_splat(tmp_path, monkeypatch, started, store, state) -> None:
    from samcloud.app.components import splat_section

    directory = make_project(tmp_path, with_cloud=False)
    folder = add_splat(directory, {"compact": 300})
    if state == "switched_off":
        write_splat_settings(directory, enabled=False)
        content = lambda: splat_section.render_splat_switch(directory, yaml.safe_load((directory / "project.samcloud.yml").read_text(encoding="utf-8")))  # noqa: E731
    else:
        (folder / "splat_meta.json").write_text("{}", encoding="utf-8")
        content = lambda: splat_section._result(directory)  # noqa: E731
    async with _page_user("/", _route(content), directory, monkeypatch) as user:
        assert _markers(user, "splat-share-button") == 0
    package = _link(directory, store, job.SPLAT, "a" * 22)
    async with _page_user("/", _route(content), directory, monkeypatch) as user:
        user.find(marker="splat-share-button").click()
        await user.should_see(marker="share-source-gone")
        assert _markers(user, "share-link") == 1 and _markers(user, "share-recreate") == 0
        user.find(marker="share-delete").click()
        await user.should_not_see(marker="splat-share-button")
    assert not package.exists() and job.get_share(directory, kind=job.SPLAT) is None


@pytest.mark.anyio
async def test_other_links_stay_reachable_without_their_data(tmp_path, monkeypatch, started, store) -> None:
    directory = make_project(tmp_path, with_cloud=False, refinement="pending")

    def content() -> None:
        share_ui.render_share_button(directory, None)
        share_ui.render_project_share_button(directory, None)

    async with _page_user("/", _route(content), directory, monkeypatch) as user:
        assert _markers(user, "project-share-button") == 0 and "disable" in _element(user, "share-button").props
    _link(directory, store, job.POINTCLOUD, "b" * 22)
    _link(directory, store, job.PROJECT, "c" * 22)
    async with _page_user("/", _route(content), directory, monkeypatch) as user:
        assert _markers(user, "project-share-button") == 1 and "disable" not in _element(user, "share-button").props


@pytest.mark.parametrize("expired", [False, True])
def test_a_link_that_cannot_be_deleted_is_not_forgotten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expired: bool) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    add_splat(directory, {"compact": 300})
    _link(directory, tmp_path / "site", job.SPLAT, "d" * 22, **({"expires_at": "2020-01-01T00:00:00+00:00"} if expired else {}))

    def broken(*_args: Any, **_options: Any) -> Any:
        raise share_ui.ProviderError("offline")

    monkeypatch.setattr(job, "get_provider", broken)
    result, _site = _share(directory, tmp_path, kind=job.SPLAT)
    block = job.get_share(directory, kind=job.SPLAT)
    if expired:
        assert result and block["share_id"] == result["share_id"]
    else:
        assert result is None and block["share_id"] == "d" * 22 and "offline" in job.read_progress(directory, kind=job.SPLAT)["error"]


class _Store(LocalProvider):
    """Counts the deletions; they can be slow or fail."""

    def __init__(self, directory: Path) -> None:
        super().__init__(directory)
        self.deleted: list[str] = []
        self.fails = False
        self.go_on = threading.Event()
        self.go_on.set()

    def delete(self, share_id: str) -> None:
        self.deleted.append(share_id)
        assert self.go_on.wait(20)
        if self.fails:
            raise share_ui.ProviderError("offline")
        super().delete(share_id)


@pytest.fixture
def deletion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, _Store, Any]:
    """A project that really gets deleted, its store and the page with the open question."""
    from samcloud.app.pages import projects as projects_page

    directory = make_project(tmp_path / "projects", with_cloud=False)
    monkeypatch.setattr(projects_page.state.projects, "projects_directory", directory.parent)
    remote = _Store(tmp_path / "site")
    monkeypatch.setattr(job, "get_provider", lambda *_args, **_options: remote)
    return directory, remote, _route(lambda: projects_page._confirm_delete(directory, lambda: None))


async def _until(condition: Any) -> None:
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("timeout")


@pytest.mark.anyio
async def test_deleting_a_project_deletes_all_its_links_first(deletion, monkeypatch) -> None:
    directory, remote, route = deletion
    packages = [_link(directory, remote.directory, job.SPLAT, "e" * 22), _link(directory, remote.directory, job.PROJECT, "f" * 22),
                _link(directory, remote.directory, job.POINTCLOUD, "g" * 22, expires_at="2020-01-01T00:00:00+00:00")]
    async with _page_user("/", route, directory, monkeypatch) as user:
        await user.should_see(marker="project-delete-shares")
        user.find(marker="project-delete-confirm").click()
        await _until(lambda: not directory.exists())
    assert not any(package.exists() for package in packages) and len(remote.deleted) == 3, "an expired link too"


@pytest.mark.anyio
async def test_nothing_is_deleted_after_a_cancel_and_a_double_click_runs_once(deletion, monkeypatch) -> None:
    directory, remote, route = deletion
    _link(directory, remote.directory, job.SPLAT, "e" * 22)
    remote.go_on.clear()  # the storage answers slowly
    async with _page_user("/", route, directory, monkeypatch) as user:
        dialog = next(element for element in user.client.elements.values() if type(element).__name__ == "Dialog")
        confirm, cancel = _element(user, "project-delete-confirm"), _element(user, "project-delete-cancel")
        user.find(marker="project-delete-confirm").click()
        user.find(marker="project-delete-confirm").click()
        await _until(lambda: remote.deleted)
        assert not confirm.enabled and not cancel.enabled and "persistent" in dialog.props
        dialog.close()  # what a click beside the dialog or a cancel already on its way does
        remote.go_on.set()
        await _until(lambda: job.get_share(directory, kind=job.SPLAT) is None)
        await asyncio.sleep(0.5)
        assert directory.is_dir() and (directory / "project.samcloud.yml").is_file()
    assert len(remote.deleted) == 1


@pytest.mark.anyio
async def test_project_stays_when_the_page_is_closed_meanwhile(deletion, monkeypatch, caplog) -> None:
    from samcloud.app.pages import projects as projects_page

    directory, remote, route = deletion
    _link(directory, remote.directory, job.SPLAT, "e" * 22)
    remote.go_on.clear()
    looked: list[Path] = []
    async with _page_user("/", route, directory, monkeypatch) as user:
        user.find(marker="project-delete-confirm").click()
        await _until(lambda: remote.deleted)
        monkeypatch.setattr(projects_page, "online_shares", lambda path: looked.append(path) or [])
        user.client.delete()
        remote.go_on.set()
        await _until(lambda: job.get_share(directory, kind=job.SPLAT) is None)
        await asyncio.sleep(0.5)
        assert (directory / "project.samcloud.yml").is_file() and looked == []
    assert not [record for record in caplog.records if record.exc_info or record.levelname == "ERROR"]


@pytest.mark.anyio
async def test_double_click_deletes_once(deletion, monkeypatch) -> None:
    from samcloud.app.pages import projects as projects_page

    directory, remote, route = deletion
    _link(directory, remote.directory, job.SPLAT, "e" * 22)
    calls: list[Path] = []
    real = projects_page.delete_project
    monkeypatch.setattr(projects_page, "delete_project", lambda root, path: (calls.append(path), real(root, path)))
    async with _page_user("/", route, directory, monkeypatch) as user:
        for _ in range(3):
            user.find(marker="project-delete-confirm").click()
        await _until(lambda: not directory.exists())
        await asyncio.sleep(0.3)
    assert calls == [directory] and len(remote.deleted) == 1


@pytest.mark.anyio
async def test_processing_that_starts_meanwhile_keeps_the_project(deletion, monkeypatch) -> None:
    from samcloud.app.pages import projects as projects_page

    directory, remote, route = deletion
    _link(directory, remote.directory, job.SPLAT, "e" * 22)
    remote.go_on.clear()
    async with _page_user("/", route, directory, monkeypatch) as user:
        user.find(marker="project-delete-confirm").click()
        await _until(lambda: remote.deleted)
        monkeypatch.setattr(projects_page.state.processing, "is_running", lambda _project: True)
        remote.go_on.set()
        await user.should_see("still being processed or shared", retries=50)
        assert directory.is_dir()


@pytest.mark.anyio
@pytest.mark.parametrize("anyway", [False, True])
async def test_a_link_that_stays_online_needs_a_second_yes(deletion, monkeypatch, anyway) -> None:
    directory, remote, route = deletion
    package = _link(directory, remote.directory, job.SPLAT, "e" * 22, expires_at="2099-02-03T00:00:00+00:00")
    remote.fails = True
    async with _page_user("/", route, directory, monkeypatch) as user:
        user.find(marker="project-delete-confirm").click()
        await user.should_see(marker="project-delete-links-online", retries=50)
        await user.should_see("https://example.test/" + "e" * 22)
        await user.should_see("2099")
        assert directory.is_dir() and "autofocus" in _element(user, "project-delete-keep").props
        user.find(marker="project-delete-anyway" if anyway else "project-delete-keep").click()
        if anyway:
            await _until(lambda: not directory.exists())
        else:
            await asyncio.sleep(0.5)
            assert directory.is_dir() and job.get_share(directory, kind=job.SPLAT)
    assert package.exists()


@pytest.mark.anyio
async def test_an_expired_link_that_cannot_be_deleted_blocks_nothing(deletion, monkeypatch) -> None:
    directory, remote, route = deletion
    _link(directory, remote.directory, job.PROJECT, "f" * 22, expires_at="2020-01-01T00:00:00+00:00")
    remote.fails = True
    async with _page_user("/", route, directory, monkeypatch) as user:
        user.find(marker="project-delete-confirm").click()
        await _until(lambda: not directory.exists())
    assert remote.deleted == ["f" * 22]


@pytest.mark.parametrize("kind", job.KINDS, ids=lambda kind: kind.name)
def test_a_running_share_blocks_the_deletion_of_its_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: job.ShareKind) -> None:
    from samcloud.app.pages import projects as projects_page

    directory = make_project(tmp_path, with_cloud=False)
    assert not projects_page._project_is_processing(directory)
    monkeypatch.setattr(job.share_manager, "is_running", lambda _project, *, kind=job.POINTCLOUD, running=kind: kind is running)
    assert projects_page._project_is_processing(directory)


# outdated splat --------------------------------------------------------------------------------------------------------

def _make_outdated(directory: Path) -> None:
    path = directory / "products" / "splat" / "splat_meta.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "outdated": True}), encoding="utf-8")


def test_a_splat_of_another_trainer_stays_shareable(tmp_path: Path) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    add_splat(directory, {"fine": 900, "compact": 300})
    write_splat_settings(directory, trainer="gsplat")  # the finished splat is from PERF-GS
    assert load_splat_meta(directory)["outdated_reason"] == "trainer"
    assert splat_share.file_sizes(directory) and not splat_share.splat_outdated(directory)


def test_an_outdated_splat_is_not_shared(tmp_path: Path) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    add_splat(directory, {"compact": 300})
    assert splat_share.file_sizes(directory) and not splat_share.splat_outdated(directory)
    _make_outdated(directory)
    assert splat_share.file_sizes(directory) == {} and splat_share.splat_outdated(directory)
    result, _site = _share(directory, tmp_path, kind=job.SPLAT)
    assert result is None and "outdated" in job.read_progress(directory, kind=job.SPLAT)["error"]


@pytest.mark.anyio
async def test_dialogs_say_why_an_outdated_splat_is_missing_and_keep_its_link(tmp_path, monkeypatch, started, store) -> None:
    directory = _complete_project(tmp_path)
    add_splat(directory, {"compact": 300})
    _make_outdated(directory)
    async with _page_user("/", _route(lambda: share_ui.ShareDialog(directory, kind=job.PROJECT).open()), directory, monkeypatch) as user:
        await user.should_see(marker="share-splat-outdated")
        assert _markers(user, "share-splat") == 0
    _link(directory, store, job.SPLAT, "a" * 22)
    async with _page_user("/", _route(lambda: share_ui.render_splat_share_button(directory)), directory, monkeypatch) as user:
        user.find(marker="splat-share-button").click()
        await user.should_see(marker="share-splat-outdated")
        assert _markers(user, "share-link") == _markers(user, "share-delete") == 1 and _markers(user, "share-recreate") == 0


@pytest.mark.skipif(not CHROME.is_file() or importlib.util.find_spec("websockets") is None, reason="Chrome or websockets missing")
def test_whole_cloud_is_inside_the_view_at_every_size(tmp_path: Path) -> None:
    from test_share_export import local_potree

    if not local_potree.POTREE_CONVERTER.is_file():
        pytest.skip("PotreeConverter missing")
    directory = make_project(tmp_path, points=40_000)
    result, site = _share(directory, tmp_path, kind=job.POINTCLOUD)
    assert result
    corners = """(() => { const v = samcloudShareViewer, pc = v.scene.pointclouds[0], a = document.querySelector('#potree-area').getBoundingClientRect();
      const b = pc.boundingBox.clone(), camera = v.scene.getActiveCamera(), ys = [], xs = [];
      b.min.fromArray(LOW); b.max.fromArray(HIGH); camera.updateMatrixWorld(true);
      for (let i = 0; i < 8; i++) { const p = b.min.clone().set((i & 1 ? b.max : b.min).x, (i & 2 ? b.max : b.min).y, (i & 4 ? b.max : b.min).z).project(camera);
        xs.push(a.left + (p.x + 1) / 2 * a.width); ys.push(a.top + (1 - p.y) / 2 * a.height); }
      return [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys), document.querySelector('.share-toolbar').getBoundingClientRect().bottom, a.bottom, innerWidth, innerHeight]; })()"""
    low, high = json.loads((site / result["share_id"] / "data" / "legend.json").read_text(encoding="utf-8"))["view"]
    assert 0 <= low[0] < 1 and 59 < high[0] <= 60 and 7.5 < high[2] < 8.5, "the points, not the cube of the octree"
    corners = corners.replace("LOW", str(low)).replace("HIGH", str(high))
    with browse(site / result["share_id"], tmp_path / "chrome") as page:
        for width, height, phone in ((1440, 900, False), (375, 812, True), (812, 375, True)):
            page.open("index.html", width, height, phone=phone)
            page.wait("window.samcloudShareViewer && samcloudShareViewer.scene.pointclouds.length && samcloudShareViewer.scene.view.position.length() > 1")
            page.js("new Promise(done => setTimeout(done, 2500))")
            left, right, top, bottom, bar, end, inner_width, inner_height = page.js(corners)
            assert 0 <= left and right <= inner_width and bar <= top and bottom <= end <= inner_height, (width, height, left, right, top, bottom, bar, end)
            assert right - left > 0.85 * inner_width or bottom - top > 0.8 * (end - bar), "as large as the view allows"
