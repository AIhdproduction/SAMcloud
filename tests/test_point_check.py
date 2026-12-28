# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A coordinate file with too few points is said clearly."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from conftest import use_language
from samcloud.app.pages import home as home_page
from samcloud.app.state import state
from test_photos_without_gps import TARGETS, _control_points_route, _home_route, _project


@pytest.mark.anyio
@pytest.mark.parametrize("language, seen", [("de", "mindestens 3 Passpunkte"), ("en", "At least 3 control points")])
async def test_a_file_with_two_points_is_explained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str, seen: str) -> None:
    project = _project(tmp_path / "flight", {name: TARGETS[name] for name in ("T1", "T2")})
    monkeypatch.setattr(state, "active_project_directory", project)
    use_language(monkeypatch, language)
    async with user_simulation(root=lambda: None) as user:
        ui.page("/control-points")(_control_points_route)
        ui.page("/")(_home_route)
        for page in ("/", "/control-points"):
            await user.open(page)
            await user.should_see(seen)


@pytest.mark.parametrize("count, status", [(2, "skipped"), (3, "completed")])
def test_a_finished_run_with_two_points_skipped_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int, status: str) -> None:
    project = _project(tmp_path / "flight", {name: TARGETS[name] for name in list(TARGETS)[:count]})
    monkeypatch.setattr(state.processing, "_owns_result", lambda *_args: True)
    state.processing._watch_pipeline(project, "auto", SimpleNamespace(wait=lambda: 0))
    assert state.projects.load(project)["workflow"]["control_points"] == status
    assert home_page.too_few_points_text(project) if count == 2 else not home_page.too_few_points_text(project)
