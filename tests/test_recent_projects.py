# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Project lists show the most recently opened project first (recent_projects.json in the user config dir)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from samcloud.app.state import ApplicationState
from samcloud.core.project_manager import (
    PROJECT_FILENAME,
    ProjectManager,
    mark_project_opened,
    read_recent_projects,
    recent_projects_file,
)


def _make_project(root: Path, name: str, updated_at: str) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    data = {"project": {"name": name, "created_at": updated_at, "updated_at": updated_at}}
    (directory / PROJECT_FILENAME).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return directory


def _projects(tmp_path: Path) -> tuple[ProjectManager, Path, Path, Path]:
    root = tmp_path / "projects"
    alpha = _make_project(root, "alpha", "2026-01-01T10:00:00+00:00")
    beta = _make_project(root, "beta", "2026-03-01T10:00:00+00:00")
    gamma = _make_project(root, "gamma", "2026-02-01T10:00:00+00:00")
    return ProjectManager(root), alpha, beta, gamma


class _FakeElement:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def classes(self, *args, **kwargs):
        return self

    style = props = classes


class _FakeUi:
    """Records the labels the home page renders, in order."""

    def __init__(self) -> None:
        self.labels: list[str] = []

    def element(self, *args, **kwargs):
        return _FakeElement()

    row = column = icon = button = element

    def label(self, text="", **kwargs):
        self.labels.append(text)
        return _FakeElement()


def _state(manager: ProjectManager) -> ApplicationState:
    app_state = ApplicationState()
    app_state.projects = manager
    return app_state


def test_recent_projects_last_opened_project_comes_first(tmp_path: Path) -> None:
    manager, alpha, beta, gamma = _projects(tmp_path)
    app_state = _state(manager)
    before = {path: (path / PROJECT_FILENAME).read_bytes() for path in (alpha, beta, gamma)}

    app_state.open_project(gamma)
    app_state.open_project(alpha)
    assert manager.discover_projects()[:2] == [alpha, gamma]

    app_state.open_project(gamma)  # opened right after alpha: same clock tick must still win
    assert manager.discover_projects() == [gamma, alpha, beta]

    # opening never touches project.samcloud.yml (updated_at stays as it was)
    assert {path: (path / PROJECT_FILENAME).read_bytes() for path in (alpha, beta, gamma)} == before
    stored = json.loads(recent_projects_file().read_text(encoding="utf-8"))
    assert set(stored) == {os.path.abspath(str(alpha)), os.path.abspath(str(gamma))}
    assert all(datetime.fromisoformat(value).tzinfo is not None for value in stored.values())


def test_recent_projects_never_opened_go_last_by_updated_at_then_name(tmp_path: Path) -> None:
    manager, alpha, beta, gamma = _projects(tmp_path)
    delta = _make_project(manager.projects_directory, "delta", "2026-03-01T10:00:00+00:00")  # same time as beta
    no_time = _make_project(manager.projects_directory, "epsilon", "")
    old = datetime(2000, 1, 1, tzinfo=timezone.utc).timestamp()
    os.utime(no_time / PROJECT_FILENAME, (old, old))  # no updated_at: the file mtime decides

    assert manager.discover_projects() == [beta, delta, gamma, alpha, no_time]

    mark_project_opened(alpha, datetime(2025, 1, 1, tzinfo=timezone.utc))  # opened long ago still beats never opened
    assert manager.discover_projects() == [alpha, beta, delta, gamma, no_time]


def test_recent_projects_broken_or_missing_json_counts_as_empty(tmp_path: Path) -> None:
    manager, alpha, beta, gamma = _projects(tmp_path)
    target = recent_projects_file()
    assert not target.exists()
    assert read_recent_projects() == {}
    assert manager.discover_projects() == [beta, gamma, alpha]

    target.parent.mkdir(parents=True, exist_ok=True)
    for broken in ("{not json", "[1, 2, 3]", json.dumps({str(gamma): "yesterday", str(beta): 5}), "\x00\xff"):
        target.write_text(broken, encoding="utf-8")
        assert read_recent_projects() == {}
        assert manager.discover_projects() == [beta, gamma, alpha]

    _state(manager).open_project(alpha)  # a broken file is replaced, opening never crashes
    assert manager.discover_projects() == [alpha, beta, gamma]
    assert list(json.loads(target.read_text(encoding="utf-8"))) == [os.path.abspath(str(alpha))]
    assert not [path.name for path in target.parent.iterdir() if path.name.endswith(".tmp")]


def test_recent_projects_entries_of_missing_folders_are_dropped_on_next_write(tmp_path: Path) -> None:
    manager, alpha, beta, gamma = _projects(tmp_path)
    gone = manager.projects_directory / "removed_project"  # never created: a project deleted outside the app
    target = recent_projects_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({
        str(gone): "2030-01-01T00:00:00+00:00",  # newest time of all, must not decide anything
        str(beta): "2026-06-01T00:00:00+00:00",
    }), encoding="utf-8")
    assert manager.discover_projects()[0] == beta  # the gone entry is ignored by the order

    _state(manager).open_project(alpha)

    stored = json.loads(target.read_text(encoding="utf-8"))
    assert set(stored) == {os.path.abspath(str(alpha)), str(beta)}
    assert datetime.fromisoformat(stored[os.path.abspath(str(alpha))]) < datetime(2030, 1, 1, tzinfo=timezone.utc)
    assert not gone.exists()  # only the JSON entry went; no folder was created or touched
    assert all(path.is_dir() for path in (alpha, beta, gamma))
    assert manager.discover_projects() == [alpha, beta, gamma]


def test_recent_projects_creating_a_project_counts_as_opening(tmp_path: Path) -> None:
    manager, alpha, beta, gamma = _projects(tmp_path)
    mark_project_opened(alpha, datetime.now(timezone.utc) - timedelta(minutes=5))

    created = manager.create_project("zulu", "D:/images", capture_type="camera", class_set="indoor")

    assert manager.discover_projects()[:2] == [created, alpha]
    created_data = yaml.safe_load((created / PROJECT_FILENAME).read_text(encoding="utf-8"))
    assert created_data["project"]["name"] == "zulu"


def test_recent_projects_home_page_shows_last_opened_first(tmp_path: Path, monkeypatch) -> None:
    from samcloud.app.pages import home

    manager, alpha, beta, gamma = _projects(tmp_path)
    app_state = _state(manager)
    app_state.open_project(alpha)
    app_state.open_project(beta)

    fake = _FakeUi()
    monkeypatch.setattr(home, "ui", fake)
    monkeypatch.setattr(home, "state", app_state)
    monkeypatch.setattr(home, "current_language", lambda: "en")
    home._render_recent_projects()

    names = [label for label in fake.labels if label in {"alpha", "beta", "gamma"}]
    assert names == ["beta", "alpha", "gamma"]
