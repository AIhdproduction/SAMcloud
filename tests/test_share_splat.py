# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Splat in shares (alone and in the project) and the common look of all share pages."""

from __future__ import annotations

import importlib.util
import json
import re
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
    assert result and result["splat"] == {"file": "compact", "size_mb": 0.0, "splats": 150, "fallback": False} and result["points"] == 150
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


@pytest.mark.parametrize("chosen", [None, "fine"])
def test_project_share_with_and_without_splat(tmp_path: Path, chosen: str | None) -> None:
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
        assert (package / "splat" / "data" / "web" / "fine.spz").is_file() and not list(package.rglob("compact.spz"))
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
        select = _element(user, "share-splat-file")
        assert select.value == "compact" and select.options == {"compact": "Compact (30 MB)", "fine": "Fine (90 MB)"}
        assert _markers(user, "share-photos") == _markers(user, "share-splat") == 0
        with user:
            select.value = "fine"
        user.find(marker="share-start").click()
        await user.should_see("is not pixelated")
        assert not started
        user.find(marker="share-confirm-yes").click()
        await user.should_see(marker="share-dialog")
    assert started == [{"kind": job.SPLAT, "splat": "fine"}]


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
        assert _element(user, "share-splat").value is True
        if not include:
            with user:
                _element(user, "share-splat").value = False
        user.find(marker="share-start").click()
        if include:
            await user.should_see(marker="share-confirm-splat")
            assert not started
            user.find(marker="share-confirm-yes").click()
            await user.should_see(marker="share-dialog")
    assert started == [{"kind": job.PROJECT, "photos": True, **({"splat": "compact"} if include else {})}]


@pytest.mark.anyio
async def test_result_names_the_smaller_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: list[dict[str, Any]]) -> None:
    directory = make_project(tmp_path, with_cloud=False)
    add_splat(directory, {"fine": 900, "compact": 300})
    path = directory / "project.samcloud.yml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["splat_share"] = {"url": "https://example.test/s", "share_id": "s", "provider": "local", "points": 150, "size_mb": 3.0,
                               "splat": {"file": "compact", "size_mb": 30.1, "splats": 150, "fallback": True}}
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    async with _page_user("/", _route(lambda: share_ui.ShareDialog(directory, kind=job.SPLAT).open()), directory, monkeypatch) as user:
        await user.should_see("150 splats, 3.0 MB")
        assert _element(user, "share-splat-result").text == "Compact (30 MB)"
        assert "smaller file was shared" in _element(user, "share-splat-fallback").text


def test_dialog_texts_exist_in_both_languages() -> None:
    german, english = (i18n.catalogue(language) for language in export.LANGUAGES)
    keys = {key for key in english if key.startswith("share.splat.")}
    assert len(keys) > 12 and keys == {key for key in german if key.startswith("share.splat.")}
