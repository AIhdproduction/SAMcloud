# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Language switch of the share pages: complete texts, start language, kept choice, frames, blocked storage, old data."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from samcloud.classification.custom import class_name, cloud_classes
from samcloud.classification.service import class_las_codes
from samcloud.share import export, project
from share_browser import CHROME, browse
from test_share_photos_browser import package  # noqa: F401 - fixture: the real pages with data that has no second language

SHARE = Path(export.__file__).parent
SCRIPTS = [*sorted(SHARE.glob("*_template/js/*.js"))]
PAGES = sorted(SHARE.glob("*_template/*.html"))
needs_browser = pytest.mark.skipif(not CHROME.is_file() or importlib.util.find_spec("websockets") is None or not (export.POTREE_ASSETS / "build").exists(),
                                   reason="Chrome, websockets or Potree missing")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_every_script_text_exists_in_both_languages() -> None:
    checked = 0
    for script in SCRIPTS:
        source = script.read_text(encoding="utf-8")
        table = re.search(r"(?:SAMLanguage\.texts\(|const TEXT = )(\{\n\s*de: \{.*?\n\s*\})\)?;\n", source, re.S)
        if table is None:
            assert script.name in {"language.js", "header.js", "hidden_cloud_navigation.js"}, script.name
            continue
        checked += 1
        texts = json.loads(subprocess.run(["node", "-e", f"console.log(JSON.stringify({table.group(1)}))"], capture_output=True, text=True,
                                          encoding="utf-8", check=True).stdout)
        assert set(texts) == set(export.LANGUAGES) and set(texts["de"]) == set(texts["en"]), script.name
        for key, german in texts["de"].items():
            assert german and texts["en"][key], key
            assert set(re.findall(r"\{\w+\}", german)) == set(re.findall(r"\{\w+\}", texts["en"][key])), key
        used = set(re.findall(r"""\b(?:t|text|setStatus|notify)\("(\w+)"[,)]""", source.replace(table.group(0), "")))
        known = set(texts["de"]) | (set(project._SHARE_IFC_TEXT_KEYS) if script.name == "share_viewer.js" else set())  # IFC texts: in the package
        assert used and used <= known, (script.name, used - known)
    assert checked == 6


def test_every_page_text_exists_in_both_languages() -> None:
    assert len(PAGES) == 5
    for page in PAGES:
        html = page.read_text(encoding="utf-8")
        assert "js/language.js" in html and "css/language.css" in html, page.name
        assert html.index("js/language.js") < min(html.index(name) for name in ("js/register.js", "js/share_viewer.js", "js/splat_page.js") if name in html)
        for kind in ("", "title-", "label-"):
            german, english = (re.findall(rf'data-{kind}{language}="([^"]+)"', html) for language in export.LANGUAGES)
            assert len(german) == len(english), (page.name, kind)
        body = re.sub(r"<(script|style)\b.*?</\1>|<!--.*?-->", "", html[html.index("<body"):], flags=re.S)
        fixed = {text.strip() for text in re.findall(r">([^<]+)<", body)} - {""}
        assert fixed <= {"SAM", "cloud", "RGB", "&times;"}, (page.name, fixed)
        assert not re.search(r'\s(?:title|aria-label)="', body), page.name


@pytest.mark.parametrize("class_set", ["indoor", "outdoor"])
def test_legend_names_every_class_in_both_languages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, class_set: str) -> None:
    config = cloud_classes(None)
    config[class_set] = [*config[class_set], "greenhouse, greenhouse"]
    for key, value in (("las_codes", 200), ("colors", "#112233"), ("labels_de", "Gewächshaus Nord")):
        config[key][class_set] = [*config[key][class_set], value]
    monkeypatch.setattr("samcloud.classification.custom.cloud_classes", lambda _directory: config)
    monkeypatch.setattr(export, "_load_project", lambda _directory: {"settings": {"classification": {"class_set": class_set}}})
    codes = class_las_codes(class_set, config)
    legend = {entry["code"]: entry for entry in export.build_legend(tmp_path, np.array([*codes, 250]))}
    assert set(legend) == {*codes, 250}
    english = {name.lower() for name in ["Unclassified", *map(class_name, config[class_set][:-1])]}
    assert english == {legend[code]["name_i18n"]["en"].lower() for code in set(codes) - {200}}
    assert legend[200]["name_i18n"] == {"de": "Gewächshaus Nord", "en": "Gewächshaus Nord"}, "the user's own name stays"
    assert legend[250]["name_i18n"] == {"de": "Klasse 250", "en": "Class 250"}
    assert all(entry["name"] == entry["name_i18n"]["de"] for entry in legend.values())


def _click(page, code: str) -> None:
    page.mouse(page.centre(f".reg-bar .language-switch button[lang={code}]"))
    page.wait(f"document.documentElement.lang === '{code}'")


BAR = "document.querySelector('.reg-bar .language-switch')"
LEGEND = "document.querySelector('.ifc-category-row')"


@needs_browser
def test_choice_is_applied_at_once_and_kept_on_every_page(package: Path, tmp_path: Path) -> None:  # noqa: F811
    with browse(package, tmp_path / "chrome") as page:
        page.open("ifc.html", 1280, 800)
        page.wait(LEGEND)
        assert page.js("document.querySelector('#fit-button').textContent") == "Einpassen", "start: the language of the share"
        page.js("document.querySelector('#categories-button').click(); document.querySelector('.ifc-category-row input').click()")
        _click(page, "en")
        assert page.js("[document.querySelector('#fit-button').textContent, document.querySelector('#photos-button').textContent]") == ["Fit", "Photos"]
        assert page.js("document.querySelector('.ifc-legend-actions').textContent") == "AllNone"
        assert page.js("document.querySelector('.ifc-category-row input').checked") is False, "hidden categories stay hidden"
        assert page.js("[...document.querySelectorAll('.reg-bar .language-switch button')].map(b => b.getAttribute('aria-pressed'))") == ["false", "true"]
        assert page.js("document.querySelector('.ifc-category-name').textContent") == "walls", "data without a second language still opens"
        assert page.js("SAMLanguage.data({ s: 'a', s_i18n: { de: 'b', en: 'c' } }, 's') + SAMLanguage.data({ s: 'a' }, 's')") == "ca"
        english = page.js("SAMLanguage.number(1234567)")

        for path, selector, text in (("index.html", ".start-card-desc", "Classified point cloud"), ("dxf.html", "#btn-layers", "Layers"),
                                     ("pc/index.html", "[data-action=legend]", "Legend")):
            page.send("Page.navigate", url=f"{page.origin}/{path}")
            page.wait(f"window.SAMLanguage && {BAR} && document.querySelector('{selector}')")
            assert page.js("document.documentElement.lang") == "en"
            assert page.js(f"document.querySelector('{selector}').textContent") == text
        page.wait("document.querySelector('#photos-button')")
        page.js("document.querySelector('.reg-bar .language-switch button[lang=de]').focus()")
        page.send("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter", windowsVirtualKeyCode=13, text="\r")
        page.send("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter", windowsVirtualKeyCode=13)
        page.wait("document.querySelector('#photos-button').textContent === 'Fotos'")
        assert english == "1,234,567" and page.js("SAMLanguage.number(1234567)") != english


@needs_browser
def test_frames_switch_together_and_blocked_storage_still_keeps_the_choice(package: Path, tmp_path: Path) -> None:  # noqa: F811
    with browse(package, tmp_path / "chrome") as page:
        page.open("index.html", 375, 740, phone=True)
        page.wait(BAR)
        assert page.js("(() => { const b = document.querySelector('.reg-bar .language-switch button').getBoundingClientRect(); return b.width >= 44 && b.height >= 44; })()")
        assert page.js("document.documentElement.scrollWidth <= innerWidth && document.querySelector('.reg-bar').scrollWidth <= innerWidth")
        page.js("new Promise(done => { const f = document.createElement('iframe'); f.src = 'dxf.html'; f.onload = done; document.body.append(f); })")
        page.tap(".reg-bar .language-switch button[lang=en]")
        page.wait("frames[0].document.querySelector('#btn-fit').textContent === 'Fit'")

    with browse(package, tmp_path / "chrome_blocked") as page:
        page.send("Page.enable")
        page.send("Page.addScriptToEvaluateOnNewDocument", source="Object.defineProperty(window, 'localStorage', { get() { throw new DOMException('blocked', 'SecurityError'); } })")
        page.open("index.html", 1280, 800)
        page.wait(BAR)
        _click(page, "en")
        page.js("document.querySelector('.reg-segment[data-key=ifc]').click()")
        page.wait(f"location.pathname.endsWith('ifc.html') && window.SAMLanguage && {BAR}")
        assert page.js("document.documentElement.lang") == "en" and not page.errors


@needs_browser
def test_point_cloud_page_without_legend_is_titled_in_the_chosen_language(package: Path, tmp_path: Path) -> None:  # noqa: F811
    root = tmp_path / "cloud"
    shutil.copytree(package / "pc", root, ignore=shutil.ignore_patterns("legend.json"))
    with browse(root, tmp_path / "chrome") as page:
        page.open("index.html", 1280, 800)
        for code, name in (("de", "Punktwolke"), ("en", "Point cloud"), ("de", "Punktwolke")):
            page.wait("document.querySelector('#project-name').textContent")
            page.js(f"document.querySelector('.language-switch button[lang={code}]').click()")
            assert page.js("[document.title, document.querySelector('#project-name').textContent, document.querySelector('#project-meta').textContent]") == [
                f"{name} – SAMcloud", name, ""]


@needs_browser
def test_ifc_panel_and_level_names_have_room_and_a_missing_model_is_explained(package: Path, tmp_path: Path) -> None:  # noqa: F811
    root = tmp_path / "share"
    shutil.copytree(package, root)
    names = {"de": "Gelände (Aussenbereich)", "en": "Site (outdoor)"}
    document = json.loads((root / "data" / "project.json").read_text(encoding="utf-8"))
    document["levels"][0]["label_i18n"] = names
    document["levels"].append({"key": "gone", "label": "gone", "dxf": None, "ifc": "data/ifc/gone/"})
    (root / "data" / "project.json").write_text(json.dumps(document), encoding="utf-8")
    categories = [{"key": f"c{index}", "label": f"c{index}", "color": "#ffffff", "count": 1, "visible": True} for index in range(9)]
    models = [{"key": key, "label": key, "glb_url": f"../data/ifc/{key}/model.glb", "matrix": np.eye(4).ravel().tolist(), "frame": "local",
               "outdoor": True, "categories": categories, "by_node": {}} for key in ("site", "gone")]
    texts = {code: {name: project._locale_text(code, key, key) for name, key in project._SHARE_IFC_TEXT_KEYS.items()} for code in export.LANGUAGES}
    overlay = {"version": 1, "models": models, "texts": texts["de"], "texts_i18n": texts}
    (root / "pc" / "data" / "ifc_overlay.json").write_text(json.dumps(overlay), encoding="utf-8")
    project._add_ifc_overlay_markup(root / "pc" / "index.html", overlay)
    project._copy_pc_ifc_loader(root)

    messages = {"de": "Datei nicht erreichbar", "en": "file not reachable"}
    with browse(root, tmp_path / "chrome") as page:
        for width, height, phone in ((1280, 800, False), (375, 740, True)):
            page.open("pc/index.html", width, height, phone=phone)
            page.wait(f"{BAR} && window.samcloudShareTouch !== undefined && document.querySelector('#legend button')")
            page.js("document.querySelector('[data-action=legend]').click(); document.querySelector('#ifc-button').click()")
            page.wait("document.querySelectorAll('#ifc-panel [data-ifc-category]').length === 9")
            assert page.js("(() => { const p = document.querySelector('#ifc-panel'); return p.clientHeight > 300 && p.scrollHeight <= p.clientHeight; })()")
            assert page.js("getComputedStyle(document.querySelector('#legend')).display") == "none", "the legend would cover the panel"
        page.js("(() => { const s = document.querySelector('#ifc-panel select'); s.value = 'gone'; s.dispatchEvent(new Event('change', { bubbles: true })); })()")
        page.wait("/IFC.*\\(/.test(document.querySelector('#status').textContent)")
        for code in ("en", "de"):
            page.js(f"document.querySelector('.reg-bar .language-switch button[lang={code}]').click()")
            assert messages[code] in page.js("document.querySelector('#status').textContent")

        for width, height, phone in ((1280, 800, False), (375, 740, True)):
            page.open("ifc.html?level=site", width, height, phone=phone)
            page.wait(f"{LEGEND} && {BAR}")
            # the select keeps the width of its longest option as long as nothing limits it
            assert page.js("(() => { const s = document.querySelector('#level-select'), w = s.offsetWidth; s.style.maxWidth = 'none'; return s.offsetWidth === w; })()")
            assert page.js("document.documentElement.scrollWidth <= innerWidth && document.querySelector('#level-control').getBoundingClientRect().right <= innerWidth")
