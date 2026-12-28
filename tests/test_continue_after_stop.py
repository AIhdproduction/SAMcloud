# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A run stopped after its alignment goes on where it was. Real processes work on a real small model and are really stopped."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from samcloud.app import application, gcp_review, processing
from samcloud.app.continue_run import next_step
from samcloud.app.state import state
from samcloud.app.stop_run import targets
from samcloud.control_points import target_proposal
from samcloud.control_points.repository import load_detections
from samcloud.core.outdated import cameras_replaced, mark_outdated
from test_photos_without_gps import TARGETS, _adjust, _clicks, _home_route, _mark, _model, _project
from test_target_proposal import FOUND, _finds, _report, _with_ground

ROOT = Path(__file__).resolve().parents[1]
HEAD = """
import json, sys, time
from pathlib import Path
sys.path[:0] = [{root!r}, {tests!r}]
project = Path(sys.argv[sys.argv.index("--project") + 1])
def reached(stage):
    (project / "reports" / "progress.json").write_text(json.dumps({{"stage": stage, "stage_key": stage, "percent": 57}}))
    (project / "ready").touch()
    time.sleep(120)
"""
SEARCH = """
from samcloud.control_points import target_proposal
from test_photos_without_gps import _adjust
target_proposal.search_photos = lambda *a, **k: reached("control_points")
_adjust(project, project / "products" / "sparse" / "pre_gcp")
"""
ADJUSTMENT = """
from samcloud.engine import pipeline
from test_photos_without_gps import _adjust
pipeline.run_gcp_bundle_adjustment = lambda *a, **k: reached("control_points")
_adjust(project, project / "products" / "sparse" / "pre_gcp")
"""
DENSE = """
from samcloud.core.outdated import cameras_replaced, mark_outdated
from test_photos_without_gps import _adjust
assert _adjust(project, project / "products" / "sparse" / "pre_gcp") is not None
stereo = project / "products" / "dense" / "stereo"
stereo.mkdir(parents=True)
mark_outdated(project / "products")
if {unfinished}:
    reached("undistortion")
for name in ("patch-match.cfg", "fusion.cfg"):
    (stereo / name).write_text("x")
cameras_replaced(project / "products")
reached("dense_stereo")
"""


class Runs:
    """Takes the place of the launched pipeline: a script with this name and project counts as its process."""

    def __init__(self, directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.directory, self.commands, self.processes, self.code = directory, [], [], ""
        monkeypatch.setattr(state, "processing", processing.ProcessingManager(state))
        monkeypatch.setattr(state.processing, "_launch", self._launch)

    def _launch(self, command: list[str], _log: Path, **_options) -> subprocess.Popen:
        self.commands.append(command)
        (self.directory / "ready").unlink(missing_ok=True)
        script = self.directory / "pipeline.py"
        script.write_text(HEAD.format(root=str(ROOT), tests=str(ROOT / "tests")) + self.code, encoding="utf-8")
        with (self.directory / "run.txt").open("w") as log:
            process = subprocess.Popen([sys.executable, str(script), "--project", str(self.directory)], stdout=log, stderr=log)
        self.processes.append(process)
        return process

    def stop(self) -> dict:
        """Wait until the process works at the wanted place, then stop it like the button does."""
        end = time.time() + 60
        while not (self.directory / "ready").exists():
            assert self.processes[-1].poll() is None and time.time() < end, (self.directory / "run.txt").read_text()
            time.sleep(0.05)
        assert state.processing.stop(self.directory, targets(state.processing, self.directory))
        assert self.processes[-1].wait(timeout=10) != 0 and not state.processing.is_running(self.directory)
        return state.projects.load(self.directory)


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    project = _project(tmp_path / "flight").resolve()
    _with_ground(_model(project / "products" / "sparse" / "pre_gcp"))
    monkeypatch.setattr(state, "active_project_directory", project)
    gcp_review._marking_model.cache_clear()
    runs = Runs(project, monkeypatch)
    yield runs
    for process in runs.processes:
        if process.poll() is None:
            process.kill()


def _wait(project: Path) -> None:
    """The state after the alignment: the workflow waits for the control points."""
    document = state.projects.load(project)
    document.setdefault("workflow", {}).update(alignment="completed", control_points="waiting", dense_cloud="not_started", classification="not_started")
    state.projects.save(project, document)


def _proposed(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(target_proposal, "search_photos", lambda *_args, **_kwargs: _finds(FOUND))
    assert _adjust(runs.directory, runs.directory / "products" / "sparse" / "pre_gcp") is None
    _wait(runs.directory)
    return runs.directory


def _marks(project: Path) -> dict:
    return {name: [(item["image"], item["u"], item["v"]) for item in entry["observations"] if item["source"] == "manual"]
            for name, entry in load_detections(project / "control_points" / "detections.json").items()}


def test_stopped_during_the_adjustment(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _proposed(runs, monkeypatch)
    _mark(project, "T9", _clicks(TARGETS["T9"], 9)[:3])
    clicks = _marks(project)
    runs.code = ADJUSTMENT
    assert application.decide_control_point_proposal({"accept": True}).status_code == 202
    document = runs.stop()
    assert document["workflow"]["alignment"] == "completed" and document["workflow"]["control_points"] == "waiting"
    assert next_step(document, project) == "control_points" and not document["processing"]["progress"]["restart"]
    assert _marks(project) == clicks and target_proposal.load_proposals(project / "control_points")["confirmed"]
    assert gcp_review.proposal_state(project) is None and gcp_review.marks_ready(project)  # not asked again
    state.processing.continue_after_control_points(project)
    assert "--resume-after-control-points" in runs.commands[-1]
    runs.stop()
    assert _adjust(project, project / "products" / "sparse" / "pre_gcp") is not None and _report(project)["gate"]["passed"]


def test_stopped_in_the_dense_cloud(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _proposed(runs, monkeypatch)
    runs.code = DENSE.format(unfinished=False)
    application.decide_control_point_proposal({"accept": True})
    document = runs.stop()
    assert next_step(document, project) == "dense_cloud"
    assert {key: document["workflow"][key] for key in ("alignment", "control_points", "dense_cloud")} == {
        "alignment": "completed", "control_points": "completed", "dense_cloud": "not_started"}
    runs.code = 'reached("dense_stereo")'
    state.processing.continue_after_control_points(project)
    assert "--resume-dense-stereo" in runs.commands[-1] and "--resume-after-control-points" not in runs.commands[-1]
    document = runs.stop()  # a second time: the adjustment of the first run still counts
    assert next_step(document, project) == "dense_cloud"
    _mark(project, "T9", _clicks(TARGETS["T9"], 9)[:3])
    assert next_step(document, project) == "control_points"  # another point moves the cameras


def test_stopped_while_the_photos_are_replaced(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _proposed(runs, monkeypatch)
    runs.code = DENSE.format(unfinished=True)
    application.decide_control_point_proposal({"accept": True})
    document = runs.stop()
    assert next_step(document, project) == "control_points" and document["workflow"]["control_points"] == "waiting"
    runs.code = 'reached("control_points")'
    state.processing.continue_after_control_points(project)  # the confirmed points of the finished adjustment are enough
    runs.stop()
    assert _adjust(project, project / "products" / "sparse" / "pre_gcp") is not None and _report(project)["gate"]["passed"]


def test_stopped_in_the_classification(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _proposed(runs, monkeypatch)
    dense = project / "products" / "dense"
    (dense / "sparse_txt").mkdir(parents=True)
    (dense / "fused.ply").write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nend_header\n" + bytes(4))
    (dense / "fused.ply.vis").write_bytes(b"x")
    runs.code = 'reached("classification")'
    application.decide_control_point_proposal({"accept": True})
    document = runs.stop()
    assert next_step(document, project) == "classification" and document["workflow"]["dense_cloud"] == "completed"
    state.processing.continue_after_control_points(project)
    assert "--resume-classification" in runs.commands[-1]
    runs.stop()
    mark_outdated(project / "products")
    cameras_replaced(project / "products")  # the cloud belongs to other cameras
    state.processing.continue_after_control_points(project)
    assert next_step(runs.stop(), project) == "control_points"


@pytest.mark.parametrize("full", [True, False])
def test_stopped_during_the_search(runs: Runs, monkeypatch: pytest.MonkeyPatch, full: bool) -> None:
    project = runs.directory
    runs.code = SEARCH
    marker = project / "products" / "database_features.json"
    marker.write_text(json.dumps({"extractor": "test"}), encoding="utf-8")
    if full:
        monkeypatch.setattr(processing, "_require_no_job", lambda _project: None)
        state.processing.start_pipeline(project)
    else:
        (project / "reports").mkdir(exist_ok=True)
        _adjust(project, project / "products" / "sparse" / "pre_gcp", search=False)
        _wait(project)
        state.processing.continue_after_control_points(project)
    document = runs.stop()
    assert document["workflow"]["alignment"] == "completed" and document["workflow"]["control_points"] == "waiting"
    assert not document["processing"]["progress"]["restart"] and json.loads(marker.read_text()) == {"extractor": "test"}
    assert gcp_review.search_open(project) and "search for the control points was stopped" in gcp_review.marks_text(project)
    state.processing.continue_after_control_points(project)  # searches again, without a new alignment
    assert "--resume-after-control-points" in runs.commands[-1]
    runs.stop()
    _proposed(runs, monkeypatch)
    assert gcp_review.proposal_state(project)["matched"] == 7 and not gcp_review.search_open(project)


def test_three_own_marks_replace_a_stopped_search(runs: Runs) -> None:
    project = runs.directory
    _adjust(project, project / "products" / "sparse" / "pre_gcp", search=False)
    _wait(project)
    for index, name in enumerate(("T1", "T2", "T3", "T4"), start=1):
        _mark(project, name, _clicks(TARGETS[name], index)[:3])
    assert not gcp_review.search_open(project) and gcp_review.marks_ready(project)


@pytest.mark.anyio
async def test_the_start_page_says_where_it_goes_on(runs: Runs, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _proposed(runs, monkeypatch)
    runs.code = DENSE.format(unfinished=False)
    application.decide_control_point_proposal({"accept": True})
    runs.stop()
    async with user_simulation(root=lambda: None) as user:
        ui.page("/")(_home_route)
        await user.open("/")
        await user.should_see("It goes on at the dense point cloud")
        await user.should_see("Continue processing")
        await user.should_not_see("Start automatic processing")


def test_a_stopped_write_leaves_the_old_marks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.control_points import repository

    path = tmp_path / "detections.json"
    repository.write_text_at_once(path, "old")
    monkeypatch.setattr(repository.os, "replace", lambda *_args: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        repository.write_text_at_once(path, "new")
    assert path.read_text() == "old"
