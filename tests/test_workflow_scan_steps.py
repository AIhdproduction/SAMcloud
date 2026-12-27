# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A laser scan project shows only the workflow steps it needs, numbered without a gap. All projects are synthetic."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from conftest import use_language
from samcloud.app import i18n
from samcloud.app.components.protocol_panel import render_protocol_panel
from samcloud.report import pdf
from samcloud.share.job import ShareJob, read_progress
from samcloud.share.ui import render_share_button
from test_workflow_live_steps import (  # noqa: F401 - panel is a fixture
    _CLIENT, _FINISHED, _fresh_run, _project, _refresh, _save, _show, _steps, _write_json, panel,
)

SCAN_STORED = {"alignment": "skipped", "control_points": "skipped", "dense_cloud": "skipped", "export": "not_started"}
EN = ["Import the scan (E57)", "Classify", "Prepare point cloud & images", "Export LAS / PLY", "DXF/IFC export"]
DE = ["Scan importieren (E57)", "Klassifizieren", "Punktwolke & Bilder aufbereiten", "LAS / PLY exportieren", "DXF/IFC-Export"]


def _scan(root: Path, workflow: dict, **extra) -> tuple[Path, dict]:
    directory, document = _project(root, {**SCAN_STORED, **workflow}, settings={"splat": {"enabled": True}}, **extra)
    document["acquisition"] = {"type": "scan", "scan": {"files": ["scan.e57"]}}
    _save(directory, document)
    return directory, document


def _numbers() -> list[str]:
    return [next(c.text for c in e.default_slot.children if "sam-step-number" in c.classes)
            for e in _CLIENT["client"].elements.values() if "sam-workflow-step" in e.classes]


@pytest.mark.anyio
@pytest.mark.parametrize("language, labels", [("en", EN), ("de", DE)])
async def test_a_finished_scan_has_five_steps(panel: Path, monkeypatch, language: str, labels: list[str]) -> None:
    use_language(monkeypatch, language)
    directory, document = _scan(panel, {"classification": "completed", "refinement": "completed"})
    async with user_simulation(root=lambda: None) as user:
        await _show(user, directory, monkeypatch)
        assert [step["label"] for step in _steps()] == labels
        assert _numbers() == ["1", "2", "3", "4", "5"]
        assert [step["complete"] for step in _steps()] == [False, True, True, False, False]
        assert "display:none" in _CLIENT["client"]._head_html
    # Only the display changes: old projects, resuming and sharing read the same stored steps as before.
    assert yaml.safe_load((directory / "project.samcloud.yml").read_text(encoding="utf-8")) == document


@pytest.mark.anyio
async def test_the_running_step_of_a_scan_is_highlighted_live(panel: Path, monkeypatch) -> None:
    directory, _ = _scan(panel, {"classification": "running", "refinement": "queued"}, processing=_fresh_run())

    def progress(running: str) -> None:
        keys = ["scan_import", "classification", "scan_cloud"]
        position = keys.index(running)
        _write_json(directory / "reports" / "progress.json", {
            "percent": 10.0, "stage": running, "stage_key": running, "started_at": time.time(), "stages": [
                {"key": key, "status": "done" if i < position else "running" if i == position else "pending",
                 "percent": 100.0 if i < position else 50.0 if i == position else 0.0, "expected_seconds": 10}
                for i, key in enumerate(keys)]})

    progress("scan_import")
    async with user_simulation(root=lambda: None) as user:
        await _show(user, directory, monkeypatch)
        for running, active in (("scan_import", 0), ("classification", 1), ("scan_cloud", 2)):
            progress(running)
            _refresh()
            assert [i for i, step in enumerate(_steps()) if step["active"]] == [active]
            assert _steps()[active]["bar"][0] == pytest.approx(0.5)
            assert len(_steps()) == 5


@pytest.mark.anyio
async def test_photo_projects_keep_their_steps(panel: Path, monkeypatch) -> None:
    directory, document = _project(panel, _FINISHED)
    document["acquisition"] = {"type": "camera"}
    _save(directory, document)
    async with user_simulation(root=lambda: None) as user:
        await _show(user, directory, monkeypatch)
        assert _numbers() == [str(number) for number in range(1, 9)]
        assert [step["label"] for step in _steps()][1:4] == ["Align cameras", "Add control points", "Build dense cloud"]
        assert "display:none" not in _CLIENT["client"]._head_html


@pytest.mark.anyio
@pytest.mark.parametrize("scan, name, german", [(True, "Prepare point cloud & images", "Punktwolke & Bilder aufbereiten"),
                                                (False, "Improve & filter", "Verbessern & filtern")])
async def test_hints_name_the_step_that_is_shown(tmp_path: Path, monkeypatch, scan: bool, name: str, german: str) -> None:
    directory, document = (_scan if scan else _project)(tmp_path, {"classification": "not_started"})

    def page() -> None:
        render_share_button(directory, document)
        render_protocol_panel(directory, document)

    page.__module__ = "tests.workflow_scan_steps_route"
    async with user_simulation(root=lambda: None) as user:
        ui.page("/hints")(page)
        await user.open("/hints")
        texts = [e.text for e in user.client.elements.values() if isinstance(e, ui.tooltip)]
        assert len(texts) == 2 and all(f'"{name}"' in text for text in texts)

    assert ShareJob(directory, config={}, provider=SimpleNamespace(max_file_bytes=1)).run() is None
    assert f"„{german}“" in read_progress(directory)["error"]


@pytest.mark.parametrize("reason", ["scan", None])
def test_protocol_heading_has_no_step_number(monkeypatch, reason) -> None:
    seen: list[str] = []
    monkeypatch.setattr(pdf, "Paragraph", lambda text, _style: seen.append(text) or SimpleNamespace())
    section = SimpleNamespace(status="not_run" if reason else "no_data", source=None, warnings=[], data={"reason": reason})
    context = SimpleNamespace(tr=pdf.Translator("en"), sections={"refinement": section}, styles={"h1": None},
                              p=lambda _text: SimpleNamespace(), no_data=lambda: SimpleNamespace())
    pdf._render_section(context, "refinement", 9)
    assert seen == [f"9&nbsp;&nbsp;Improve and filter"]


def test_the_unused_text_is_gone() -> None:
    for language in ("de", "en"):
        assert "home.status.not_needed_scan" not in i18n.catalogue(language)
