# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Automatic final pipeline stage "DXF/IFC export" (workflow step 8): flag, hook, level selection, accounting."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from conftest import use_language
from samcloud.app import i18n
from samcloud.app.dxf_controller import DxfPageController
from samcloud.app.pages.home import _processing_time_summary
from samcloud.app.processing import ProcessingManager, display_progress_text
from samcloud.dxf import job_runner as job_runner_module
from samcloud.dxf.jobs import dxf_run_metrics_path, write_dxf_run_metrics
from samcloud.dxf.levels import LEVELS_DETECTOR_VERSION
from samcloud.dxf.state import load_state, save_state
from samcloud.engine import auto_dxf, pipeline


# ------------------------------------------------------------------------------------------ setting -> flag


def _command(workflow: dict[str, Any]) -> list[str]:
    project = {
        "settings": {"workflow": workflow, "classification": {"class_set": "indoor"}, "coordinate_systems": {}},
        "acquisition": {"type": "camera", "sources": {"image_directory": "D:/images"}, "georeferencing": {}},
    }
    return ProcessingManager._pipeline_command(object(), Path("D:/demo"), project, "none")


@pytest.mark.parametrize(
    ("workflow", "expected"),
    [({}, "1"), ({"auto_dxf": True}, "1"), ({"auto_dxf": False}, "0")],
    ids=["missing key is ON", "enabled", "disabled"],
)
def test_pipeline_command_passes_auto_dxf_flag(workflow: dict[str, Any], expected: str) -> None:
    command = _command(workflow)
    assert command[command.index("--auto-dxf") + 1] == expected


def test_auto_dxf_enabled_defaults_to_on() -> None:
    assert auto_dxf.auto_dxf_enabled({}) is True
    assert auto_dxf.auto_dxf_enabled({"workflow": {}}) is True
    assert auto_dxf.auto_dxf_enabled({"workflow": {"auto_dxf": False}}) is False
    assert auto_dxf.auto_dxf_enabled(None) is True


def test_pipeline_parses_auto_dxf_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outdir = tmp_path / "proj" / "products"
    # --frame-interval 0 makes main() stop right after parsing, which is all this test needs.
    for flag, expected in (("1", True), ("0", False)):
        monkeypatch.setattr(sys, "argv", ["pipeline", "--outdir", str(outdir), "--auto-dxf", flag, "--frame-interval", "0"])
        with pytest.raises(SystemExit):
            pipeline.main()
        assert pipeline._AUTO_DXF_REQUEST["enabled"] is expected
        assert pipeline._AUTO_DXF_REQUEST["project_dir"] == (tmp_path / "proj").resolve()


# ------------------------------------------------------------------------------------------ hook behaviour


def _write_run_metrics(project: Path, status: str, started_at: str = "2999-01-01T00:00:00+00:00", total: float = 100.0) -> Path:
    reports = project / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    payload = {"status": status, "run_id": "20990101_000000Z", "started_at": started_at, "total_seconds": total, "stage_seconds": {}}
    (reports / "run_metrics.json").write_text(json.dumps(payload), encoding="utf-8")
    (reports / "run_summary.txt").write_text("Run summary\n\nWarnings\n--------\n- existing\n", encoding="utf-8")
    return reports


def _request(project: Path, enabled: bool = True) -> dict[str, Any]:
    return {"enabled": enabled, "project_dir": project, "progress_file": None, "started": 0.0}


@pytest.fixture
def stage_calls(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    calls: list[Path] = []

    def fake_run(project_dir: Path | str, *, progress_file: Any = None) -> dict[str, Any]:
        calls.append(Path(project_dir))
        return {"status": "completed", "reason": "", "total_seconds": 0.0}

    monkeypatch.setattr(auto_dxf, "run_auto_dxf", fake_run)
    return calls


def test_stage_runs_after_a_completed_run_when_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage_calls: list[Path]) -> None:
    _write_run_metrics(tmp_path, "Completed")
    monkeypatch.setattr(pipeline, "_AUTO_DXF_REQUEST", _request(tmp_path))
    pipeline.run_auto_dxf_stage()
    assert stage_calls == [tmp_path]


@pytest.mark.parametrize("status", ["Failed", "Waiting for control points"])
def test_stage_is_not_called_when_the_run_did_not_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage_calls: list[Path], status: str,
) -> None:
    _write_run_metrics(tmp_path, status)
    monkeypatch.setattr(pipeline, "_AUTO_DXF_REQUEST", _request(tmp_path))
    pipeline.run_auto_dxf_stage()
    assert stage_calls == []


def test_stage_is_not_called_without_a_fresh_run_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage_calls: list[Path]) -> None:
    monkeypatch.setattr(pipeline, "_AUTO_DXF_REQUEST", _request(tmp_path))
    pipeline.run_auto_dxf_stage()  # no run_metrics.json at all
    _write_run_metrics(tmp_path, "Completed", started_at="2000-01-01T00:00:00+00:00")  # left over from an older run
    monkeypatch.setattr(pipeline, "_AUTO_DXF_REQUEST", {**_request(tmp_path), "started": 1_000_000_000.0 * 2})
    pipeline.run_auto_dxf_stage()
    assert stage_calls == []


def test_stage_is_not_called_when_disabled_or_never_requested(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage_calls: list[Path]) -> None:
    _write_run_metrics(tmp_path, "Completed")
    monkeypatch.setattr(pipeline, "_AUTO_DXF_REQUEST", _request(tmp_path, enabled=False))
    pipeline.run_auto_dxf_stage()
    monkeypatch.setattr(pipeline, "_AUTO_DXF_REQUEST", None)
    pipeline.run_auto_dxf_stage()
    assert stage_calls == []


def test_cli_runs_the_stage_after_main_only_when_main_returns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []
    monkeypatch.setattr("sys.argv", ["pipeline", "--capture-type", "camera", "--outdir", str(tmp_path / "products")])
    monkeypatch.setattr(pipeline, "main", lambda: order.append("main"))
    monkeypatch.setattr(pipeline, "run_auto_dxf_stage", lambda: order.append("stage"))
    pipeline.run_cli()
    assert order == ["main", "stage"]

    def failing_main() -> None:
        order.append("main")
        raise RuntimeError("pipeline failed")

    order.clear()
    monkeypatch.setattr(pipeline, "main", failing_main)
    with pytest.raises(RuntimeError):
        pipeline.run_cli()
    assert order == ["main"]


def test_stage_crash_never_breaks_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_run_metrics(tmp_path, "Completed")
    monkeypatch.setattr(pipeline, "_AUTO_DXF_REQUEST", _request(tmp_path))

    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(auto_dxf, "run_after_pipeline", boom)
    pipeline.run_auto_dxf_stage()  # must not raise


# ------------------------------------------------------------------------------------------ the stage itself


class _FakeProcess:
    def __init__(self, code: int) -> None:
        self._code = code

    def wait(self) -> int:
        return self._code


class _FakeJobs:
    """Replaces DxfJobRunner.start: records the calls and mimics what the real job leaves behind."""

    def __init__(self, project: Path, fail_levels: tuple[str | None, ...] = (), detect_levels: tuple[str, ...] = ()) -> None:
        self.project = project
        self.fail_levels = fail_levels
        self.detect_levels = detect_levels
        self.calls: list[dict[str, Any]] = []
        self.progress_seen: list[dict[str, Any]] = []

    def start(self, runner: Any, action: str, las: Any, level: str | None = None, mode: str | None = None,
              source: str | None = None, variant: str | None = None, force: bool = False) -> _FakeProcess:
        self.calls.append({"action": action, "las": Path(las), "level": level, "mode": mode, "source": source, "variant": variant, "force": force})
        progress = self.project / "reports" / "progress.json"
        if progress.is_file():
            self.progress_seen.append(json.loads(progress.read_text(encoding="utf-8")))
        if action == "prepare_levels":
            state = load_state(self.project)
            state.levels = [{"id": item, "name": item, "floor_z": 0.0, "ceiling_z": 2.5, "checked": True} for item in self.detect_levels]
            save_state(self.project, state)
            return _FakeProcess(0 if self.detect_levels else 1)
        failed = level in self.fail_levels
        write_dxf_run_metrics(self.project, {
            "action": "run_all", "level": level, "status": "failed" if failed else "completed",
            "started_at": "2026-01-01T00:00:00+00:00", "finished_at": "2026-01-01T00:01:00+00:00",
            "total_seconds": 10.0, "step_seconds": {"Build orthophoto": 4.0, "Export DXF": 6.0},
        })
        return _FakeProcess(1 if failed else 0)


def _project(tmp_path: Path, *, mode: str, levels: list[dict[str, Any]] | None = None) -> Path:
    project = tmp_path / "proj"
    (project / "products" / "classified").mkdir(parents=True)
    (project / "products" / "classified" / "classified.ply").write_bytes(b"ply")
    _write_run_metrics(project, "Completed")
    state = load_state(project)
    state.mode_override = mode
    state.profile_name = "sam3_indoor" if mode == "indoor" else "sam3_outdoor"
    state.levels = levels or []
    state.segment_source = "combined"
    save_state(project, state)
    return project


def _install(monkeypatch: pytest.MonkeyPatch, jobs: _FakeJobs) -> None:
    monkeypatch.setattr(job_runner_module.DxfJobRunner, "start", lambda self, *args, **kwargs: jobs.start(self, *args, **kwargs))


def _levels(*ids: str, unchecked: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    return [{"id": item, "name": item, "floor_z": float(index), "ceiling_z": index + 2.5, "checked": item not in unchecked}
            for index, item in enumerate(ids)]


def test_level_selection_matches_the_page(tmp_path: Path) -> None:
    indoor = DxfPageController(_project(tmp_path / "a", mode="indoor", levels=_levels("level_1", "level_2", "level_3", unchecked=("level_2",))))
    assert auto_dxf.select_levels(indoor) == [str(level["id"]) for level in indoor.checked_levels()] == ["level_1", "level_3"]
    assert auto_dxf.select_levels(indoor) == indoor.review_targets()
    outdoor = DxfPageController(_project(tmp_path / "b", mode="outdoor", levels=_levels("level_1")))
    assert auto_dxf.select_levels(outdoor) == [None] == outdoor.review_targets()


def test_indoor_runs_run_all_per_level_like_the_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path, mode="indoor", levels=_levels("level_1", "level_2"))
    jobs = _FakeJobs(project)
    _install(monkeypatch, jobs)
    result = auto_dxf.run_auto_dxf(project)
    assert result["status"] == "completed" and result["levels"] == ["level_1", "level_2"]
    assert [(call["action"], call["level"]) for call in jobs.calls] == [("run_all", "level_1"), ("run_all", "level_2")]
    for call in jobs.calls:  # the page: --las classified.ply --mode --source combined --variant ortho
        assert call["las"] == (project / "products" / "classified" / "classified.ply").resolve()
        assert (call["mode"], call["source"], call["variant"], call["force"]) == ("indoor", "combined", "ortho", True)
    combined = json.loads(dxf_run_metrics_path(project).read_text(encoding="utf-8"))
    assert combined["status"] == "completed" and combined["total_seconds"] == 20.0
    assert combined["step_seconds"] == {"Build orthophoto": 8.0, "Export DXF": 12.0}


@pytest.mark.parametrize("review", ["ok", "incomplete", "skipped"])
def test_a_storey_confirmed_by_a_later_one_is_updated_in_the_same_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, review: str) -> None:
    """Level 1 is computed before level 2 shows that its glass goes on: one run must still give both windows.
    A level the AI has reviewed is not reviewed a second time, and a fresh review is not undone."""
    from openings3d_synth import make_plan
    from samcloud.bim.openings3d.model import OpeningsResult, RefinedOpening, load_openings_3d, save_openings_3d
    from samcloud.bim.openings3d.storeywindows import apply_storey_windows, candidate_entry
    from samcloud.bim.plan_model import save_plan_model

    stored = [{**level, "floor_z": index * 2.9} for index, level in enumerate(_levels("level_1", "level_2"))]
    project = _project(tmp_path, mode="indoor", levels=stored)
    window = RefinedOpening("C001", "window", [2.0, 0.0], 1.0, 0.0, 0.25, "W001", 0.1, 2.4, "points", evidence="points", line="W001", u0=1.5, u1=2.5)
    directories = {level["id"]: project / "products" / "dxf" / level["id"] / "ortho" for level in stored}

    class Jobs(_FakeJobs):
        def start(self, runner: Any, action: str, las: Any, level: str | None = None, **options: Any) -> _FakeProcess:
            if options.get("force"):  # what the plan and refinement steps of this level leave behind
                plan = make_plan(4.0)
                plan.level_id, plan.floor_z = str(level), next(item["floor_z"] for item in stored if item["id"] == level)
                plan.ceiling_z = plan.floor_z + 2.6
                save_plan_model(plan, directories[str(level)])
                own = level == "level_2"
                save_openings_3d(OpeningsResult([window] if own else [], unconfirmed=[] if own else [candidate_entry(window)]), directories[str(level)])
            apply_storey_windows(project, str(level))
            given = {key: options.pop(key) for key in list(options) if key.startswith("ai_")}
            reviews.append((str(level), given))
            process = super().start(runner, action, las, level, **options)
            metrics = json.loads(dxf_run_metrics_path(project).read_text(encoding="utf-8"))
            status = "skipped" if given.get("ai_second_pass") == "reviewed" else review
            metrics["ai_review"] = {"status": status, "line": f"{level} {status}"}
            write_dxf_run_metrics(project, metrics)
            return process

    reviews: list[tuple[str, dict[str, Any]]] = []
    jobs = Jobs(project)
    _install(monkeypatch, jobs)
    result = auto_dxf.run_auto_dxf(project, ai_review=True, ai_review_fresh=True)
    asked = {"ai_review": True, "ai_review_fresh": True}
    assert reviews == [("level_1", asked), ("level_2", asked),
                       ("level_1", {**asked, "ai_second_pass": "open"} if review == "skipped" else {"ai_review": True, "ai_second_pass": "reviewed"})]
    if review != "skipped":
        assert result["ai_review_lines"] == [f"level_1 {review}", f"level_2 {review}"]
    assert result["status"] == "completed" and result["levels"] == ["level_1", "level_2"] and result["levels_updated"] == ["level_1"]
    assert [(call["level"], call["force"]) for call in jobs.calls] == [("level_1", True), ("level_2", True), ("level_1", False)]
    assert all(len(load_openings_3d(directory).openings) == 1 for directory in directories.values())
    assert json.loads(dxf_run_metrics_path(project).read_text(encoding="utf-8"))["status"] == "completed"


def test_indoor_without_stored_levels_detects_storeys_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path, mode="indoor")
    jobs = _FakeJobs(project, detect_levels=("level_1",))
    _install(monkeypatch, jobs)
    result = auto_dxf.run_auto_dxf(project)
    assert [(call["action"], call["level"]) for call in jobs.calls] == [("prepare_levels", None), ("run_all", "level_1")]
    assert result["status"] == "completed"


def test_indoor_without_detectable_storeys_fails_with_a_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path, mode="indoor")
    jobs = _FakeJobs(project)
    _install(monkeypatch, jobs)
    result = auto_dxf.run_auto_dxf(project)
    assert result["status"] == "failed" and "storeys" in result["reason"]
    assert [call["action"] for call in jobs.calls] == ["prepare_levels"]


def test_outdoor_runs_a_single_run_all_without_level(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path, mode="outdoor")
    jobs = _FakeJobs(project)
    _install(monkeypatch, jobs)
    result = auto_dxf.run_auto_dxf(project)
    assert result["status"] == "completed" and result["mode"] == "outdoor"
    assert [(call["action"], call["level"], call["mode"]) for call in jobs.calls] == [("run_all", None, "outdoor")]


def test_unknown_profile_is_skipped_with_a_recorded_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path, mode="outdoor")
    state = load_state(project)
    state.profile_name = None
    save_state(project, state)
    jobs = _FakeJobs(project)
    _install(monkeypatch, jobs)
    monkeypatch.setattr(DxfPageController, "profile", property(lambda self: None))
    result = auto_dxf.run_auto_dxf(project)
    assert result["status"] == "skipped" and "profile" in result["reason"]
    assert jobs.calls == []
    assert "skipped" in (project / "reports" / "run_summary.txt").read_text(encoding="utf-8")


def test_failure_keeps_the_run_completed_records_failed_metrics_and_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path, mode="indoor", levels=_levels("level_1", "level_2"))
    metrics_before = (project / "reports" / "run_metrics.json").read_text(encoding="utf-8")
    jobs = _FakeJobs(project, fail_levels=("level_2",))
    _install(monkeypatch, jobs)

    result = auto_dxf.run_after_pipeline(project)

    assert result is not None and result["status"] == "failed" and result["failed_levels"] == ["level_2"]
    assert (project / "reports" / "run_metrics.json").read_text(encoding="utf-8") == metrics_before, "processing status stays Completed"
    assert json.loads(dxf_run_metrics_path(project).read_text(encoding="utf-8"))["status"] == "failed"
    summary = (project / "reports" / "run_summary.txt").read_text(encoding="utf-8")
    assert "- existing" in summary and summary.count("WARNING [auto DXF/IFC]") == 1 and "level_2" in summary
    assert json.loads((project / "reports" / "auto_dxf.json").read_text(encoding="utf-8"))["status"] == "failed"

    # A later successful run replaces the warning instead of stacking another one.
    jobs.fail_levels = ()
    assert auto_dxf.run_auto_dxf(project)["status"] == "completed"
    assert "WARNING [auto DXF/IFC]" not in (project / "reports" / "run_summary.txt").read_text(encoding="utf-8")


def test_unexpected_error_inside_the_stage_is_recorded_not_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path, mode="outdoor")

    def boom(self: Any, *args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(job_runner_module.DxfJobRunner, "start", boom)
    result = auto_dxf.run_auto_dxf(project)
    assert result["status"] == "failed" and "disk full" in result["reason"]
    assert "WARNING [auto DXF/IFC]" in (project / "reports" / "run_summary.txt").read_text(encoding="utf-8")


def test_run_metrics_total_excludes_the_auto_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path, mode="outdoor")
    reports = project / "reports"
    run = {"status": "Completed", "run_id": "20990101_000000Z", "started_at": "2026-11-17T10:00:00+00:00", "total_seconds": 1000.0,
           "stage_seconds": {"Sparse reconstruction": 400.0, "Dense stereo": 500.0}}
    (reports / "run_metrics.json").write_text(json.dumps(run), encoding="utf-8")
    (reports / "run_metrics_20990101_000000Z.json").write_text(json.dumps(run), encoding="utf-8")
    jobs = _FakeJobs(project)
    _install(monkeypatch, jobs)

    auto_dxf.run_auto_dxf(project)

    for name in ("run_metrics.json", "run_metrics_20990101_000000Z.json"):
        assert json.loads((reports / name).read_text(encoding="utf-8"))["total_seconds"] == 1000.0
    summary = _processing_time_summary(project)
    assert summary is not None
    assert summary["groups"]["DXF/IFC-Export"] == 10.0
    assert summary["total_seconds"] == 1010.0, "pipeline 1000 s + DXF/IFC 10 s, counted once"
    assert "Übrige Schritte" not in summary["groups"] or summary["groups"]["Übrige Schritte"] == 100.0


def test_progress_json_gets_the_dxf_ifc_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path, mode="indoor", levels=_levels("level_1", "level_2"))
    progress_file = project / "reports" / "progress.json"
    progress_file.write_text(json.dumps({"percent": 100.0, "stage": "Complete", "stages": [{"key": "classification", "status": "done"}]}), encoding="utf-8")
    jobs = _FakeJobs(project)
    _install(monkeypatch, jobs)

    auto_dxf.run_auto_dxf(project, progress_file=progress_file)

    assert [(item["stage"], item["detail"]) for item in jobs.progress_seen] == [
        ("DXF/IFC export", "level_1 (1/2)"), ("DXF/IFC export", "level_2 (2/2)"),
    ]
    assert all(item["percent"] == 100.0 and item["stages"] for item in jobs.progress_seen), "steps 1-6 stay complete"
    final = json.loads(progress_file.read_text(encoding="utf-8"))
    assert (final["stage"], final["percent"]) == ("Complete", 100.0)


def test_standalone_main_returns_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    project = _project(tmp_path, mode="outdoor")
    jobs = _FakeJobs(project)
    _install(monkeypatch, jobs)
    assert auto_dxf.main(["--project", str(project)]) == 0
    jobs.fail_levels = (None,)
    assert auto_dxf.main(["--project", str(project)]) == 1
    capsys.readouterr()


# ------------------------------------------------------------------------------------------ texts


@pytest.mark.parametrize("language", ["de", "en"])
def test_locale_keys_exist(monkeypatch: pytest.MonkeyPatch, language: str) -> None:
    catalogue = i18n.catalogue(language)
    for key in ("workflow.stage.dxf_ifc", "projects.create.auto_dxf", "settings.processing.auto_dxf"):
        assert catalogue.get(key), f"{key} missing in {language}"
    if language == "de":
        assert "automatisch" in catalogue["projects.create.auto_dxf"]
        use_language(monkeypatch, "de")
        i18n.reload_translations()
        assert display_progress_text(auto_dxf.STAGE_TEXT) == "DXF/IFC-Export"


# ------------------------------------------------------------------------------------------ stored storeys after a re-classify


def _auto_levels(*count: int) -> list[dict[str, Any]]:
    """Storeys exactly as run_levels writes them (ids level_N, names N, all checked)."""
    return [{"id": f"level_{n}", "name": str(n), "floor_z": 3.0 * (n - 1), "ceiling_z": 3.0 * (n - 1) + 2.4, "checked": True} for n in count]


def _reclassify(project: Path) -> Path:
    """A re-classified cloud: new bytes and a newer modification time than the stored stamp / preview."""
    import os

    cloud = project / "products" / "classified" / "classified.ply"
    cloud.write_bytes(b"ply re-classified")
    stat = cloud.stat()
    os.utime(cloud, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
    return cloud


def _with_meta(project: Path, source: str, stamp: list[int] | None, detector: int | None = LEVELS_DETECTOR_VERSION) -> None:
    state = load_state(project)
    state.levels_meta = {"source": source, "cloud": stamp, **({} if detector is None else {"detector": detector})}
    save_state(project, state)


def _write_preview(project: Path, las: Path) -> None:
    dxf = project / "products" / "dxf"
    dxf.mkdir(parents=True, exist_ok=True)
    (dxf / "preview.npz").write_bytes(b"npz")
    (dxf / "las_info.json").write_text(json.dumps({"las_path": str(las.resolve())}), encoding="utf-8")


def test_state_round_trips_levels_meta_and_previous_levels(tmp_path: Path) -> None:
    from samcloud.dxf.state import DxfProjectState, cloud_stamp, mark_levels_detected, mark_levels_edited

    cloud = tmp_path / "cloud.ply"
    cloud.write_bytes(b"ply")
    state = DxfProjectState(levels=_auto_levels(1))
    assert "levels_meta" not in state.to_dict() and "previous_levels" not in state.to_dict()  # old states stay byte-identical
    mark_levels_detected(state, cloud)
    assert state.levels_meta == {"source": "detected", "cloud": cloud_stamp(cloud), "detector": LEVELS_DETECTOR_VERSION}
    mark_levels_edited(state)
    assert state.levels_meta["source"] == "user" and state.levels_meta["cloud"] == cloud_stamp(cloud)
    state.previous_levels = {"levels": _auto_levels(1, 2), "reason": "x"}
    again = DxfProjectState.from_dict(json.loads(json.dumps(state.to_dict())))
    assert again.levels_meta == state.levels_meta and again.previous_levels == state.previous_levels


def test_detected_storeys_of_the_current_cloud_are_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf.state import cloud_stamp

    project = _project(tmp_path, mode="indoor", levels=_auto_levels(1, 2))
    _with_meta(project, "detected", cloud_stamp(project / "products" / "classified" / "classified.ply"))
    jobs = _FakeJobs(project, detect_levels=("level_1",))
    _install(monkeypatch, jobs)
    result = auto_dxf.run_auto_dxf(project)
    assert [(call["action"], call["level"]) for call in jobs.calls] == [("run_all", "level_1"), ("run_all", "level_2")]
    assert "levels_redetected" not in result and load_state(project).previous_levels is None


def test_reclassified_cloud_redetects_detected_storeys_and_keeps_the_old_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf.state import cloud_stamp

    project = _project(tmp_path, mode="indoor", levels=_auto_levels(1, 2))
    _with_meta(project, "detected", cloud_stamp(project / "products" / "classified" / "classified.ply"))
    _reclassify(project)
    jobs = _FakeJobs(project, detect_levels=("level_1",))  # the fake storey 2 is gone in the new cloud
    _install(monkeypatch, jobs)
    result = auto_dxf.run_auto_dxf(project)
    assert [(call["action"], call["level"]) for call in jobs.calls] == [("prepare_levels", None), ("run_all", "level_1")]
    assert result["status"] == "completed" and "changed" in result["levels_redetected"]
    previous = load_state(project).previous_levels
    assert previous is not None and [level["id"] for level in previous["levels"]] == ["level_1", "level_2"]
    assert previous["levels_meta"]["source"] == "detected"


def test_user_edited_storeys_survive_a_reclassify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path, mode="indoor", levels=_auto_levels(1, 2))
    controller = DxfPageController(project)
    controller.move_level("level_1", ceiling_z=2.31)  # an edit on the DXF/IFC page
    assert load_state(project).levels_meta["source"] == "user"
    _reclassify(project)
    jobs = _FakeJobs(project, detect_levels=("level_1",))
    _install(monkeypatch, jobs)
    result = auto_dxf.run_auto_dxf(project)
    assert [(call["action"], call["level"]) for call in jobs.calls] == [("run_all", "level_1"), ("run_all", "level_2")]
    assert "levels_redetected" not in result
    assert load_state(project).levels[0]["ceiling_z"] == pytest.approx(2.31)


@pytest.mark.parametrize("edit", ["rename", "uncheck", "delete", "add"])
def test_every_storey_edit_on_the_page_marks_the_storeys_as_user_edited(tmp_path: Path, edit: str) -> None:
    project = _project(tmp_path, mode="indoor", levels=_auto_levels(1, 2))
    controller = DxfPageController(project)
    actions = {
        "rename": lambda: controller.rename_level("level_1", "EG"),
        "uncheck": lambda: controller.set_level_checked("level_2", False),
        "delete": lambda: controller.delete_level("level_2"),
        "add": lambda: controller.add_level(6.0, 8.4),
    }
    actions[edit]()
    assert load_state(project).levels_meta["source"] == "user"


def test_run_levels_records_detected_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import logging

    import numpy as np

    from samcloud.dxf import jobs as jobs_module
    from samcloud.dxf.cancel import CancelToken
    from samcloud.dxf.levels import Level
    from samcloud.dxf.state import cloud_stamp

    project = _project(tmp_path, mode="indoor", levels=_auto_levels(1, 2))
    cloud = project / "products" / "classified" / "classified.ply"
    monkeypatch.setattr(jobs_module, "_load_points_for_analysis", lambda *args, **kwargs: (np.zeros((3, 3)), np.zeros(3, dtype=np.uint8)))
    monkeypatch.setattr(jobs_module, "detect_levels", lambda *args, **kwargs: [Level("level_1", "1", -0.05, 2.41, 10, 1.0, False)])
    jobs_module.run_levels(project, cloud, lambda *args, **kwargs: None, CancelToken(), logging.getLogger("test"))
    state = load_state(project)
    assert [level["id"] for level in state.levels] == ["level_1"]
    assert state.levels_meta == {"source": "detected", "cloud": cloud_stamp(cloud), "detector": LEVELS_DETECTOR_VERSION}
    assert jobs_module.levels_redetect_reason(project, cloud) is None
    _reclassify(project)
    assert "changed" in jobs_module.levels_redetect_reason(project, cloud)


def test_legacy_levels_with_edits_or_unverifiable_heights_are_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf.jobs import levels_redetect_reason

    # written before levels_meta existed; user only moved the storey heights, so it looks exactly like detected storeys
    moved = [{**level, "floor_z": level["floor_z"] + 0.35, "ceiling_z": level["ceiling_z"] + 0.35} for level in _auto_levels(1, 2)]
    project = _project(tmp_path / "a", mode="indoor", levels=moved)
    cloud = project / "products" / "classified" / "classified.ply"
    _write_preview(project, cloud)
    assert levels_redetect_reason(project, cloud) is None
    _reclassify(project)  # stale preview
    assert levels_redetect_reason(project, cloud) is None
    jobs = _FakeJobs(project, detect_levels=("level_1",))
    _install(monkeypatch, jobs)
    auto_dxf.run_auto_dxf(project)
    assert "prepare_levels" not in [call["action"] for call in jobs.calls]
    assert load_state(project).levels == moved
    # renamed / unchecked legacy storeys and a project without a preview: keep as well
    edited = ([{**_auto_levels(1)[0], "name": "EG"}], [_auto_levels(1, 2)[0], {**_auto_levels(1, 2)[1], "checked": False}])
    for index, levels in enumerate(edited):
        other = _project(tmp_path / f"b{index}", mode="indoor", levels=levels)
        other_cloud = other / "products" / "classified" / "classified.ply"
        _write_preview(other, other_cloud)
        _reclassify(other)
        assert levels_redetect_reason(other, other_cloud) is None
    bare = _project(tmp_path / "c", mode="indoor", levels=_auto_levels(1))
    assert levels_redetect_reason(bare, bare / "products" / "classified" / "classified.ply") is None


@pytest.fixture
def legacy_level_project(tmp_path: Path) -> tuple[Path, Path]:
    import numpy as np

    from samcloud.dxf.config import LevelsConfig
    from samcloud.dxf.levels import detect_levels

    project = _project(tmp_path, mode="indoor")
    heights = np.repeat([-0.053, 2.347, 2.408], [1200, 300, 900])
    xyz = np.column_stack((np.zeros_like(heights), np.zeros_like(heights), heights))
    classes = np.repeat([102, 102, 101], [1200, 300, 900])
    np.savez(project / "products/dxf/preview.npz", xyz=xyz, cls=classes, scale_factor=1.0)
    old = detect_levels(xyz, classes, config=LevelsConfig(fake_floor_below_ceiling_m=0.0, fake_floor_above_ceiling_m=0.0))
    assert len(old) == 2
    state = load_state(project)
    state.levels = [
        {"id": level.id, "name": level.name, "floor_z": level.floor_z, "ceiling_z": level.ceiling_z, "checked": True}
        for level in old
    ]
    save_state(project, state)
    return project, project / "products/classified/classified.ply"


def test_legacy_levels_are_redetected_once(legacy_level_project: tuple[Path, Path]) -> None:
    import logging

    from samcloud.dxf.cancel import CancelToken
    from samcloud.dxf.jobs import levels_redetect_reason, run_levels
    from samcloud.dxf.state import cloud_stamp

    project, cloud = legacy_level_project
    assert levels_redetect_reason(project, cloud)
    run_levels(project, cloud, lambda *_: None, CancelToken(), logging.getLogger(__name__))
    state = load_state(project)
    assert [level["id"] for level in state.levels] == ["level_1"]
    assert state.levels_meta == {"source": "detected", "cloud": cloud_stamp(cloud), "detector": LEVELS_DETECTOR_VERSION}
    assert levels_redetect_reason(project, cloud) is None


@pytest.mark.parametrize("edit", ["name", "floor_z", "ceiling_z", "checked", "deleted", "log"])
def test_user_edited_legacy_levels_survive_export(legacy_level_project: tuple[Path, Path], edit: str,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    project, _ = legacy_level_project
    state = load_state(project)
    if edit == "log":
        history = project / "products/assistant/level_2/edits.json"
        history.parent.mkdir(parents=True)
        history.write_text(json.dumps({"version": 1, "edits": []}), encoding="utf-8")
    elif edit == "deleted":
        state.levels.pop()
    else:
        state.levels[0][edit] = {"name": "Lobby", "floor_z": -0.052, "ceiling_z": 2.407, "checked": False}[edit]
    save_state(project, state)
    _reclassify(project)
    jobs = _FakeJobs(project)
    _install(monkeypatch, jobs)
    result = auto_dxf.run_auto_dxf(project)
    assert result["status"] == "completed"
    assert all(call["action"] == "run_all" for call in jobs.calls)
    assert load_state(project).levels == state.levels


@pytest.mark.parametrize("edits", ["unchecked", "deleted"])
def test_prepare_levels_preserves_an_empty_user_selection(legacy_level_project: tuple[Path, Path], edits: str) -> None:
    import logging

    from samcloud.dxf.cancel import CancelToken
    from samcloud.dxf.jobs import run_prepare_levels

    project, cloud = legacy_level_project
    controller = DxfPageController(project)
    for level in controller.available_levels():
        if edits == "unchecked":
            controller.set_level_checked(level["id"], False)
        else:
            controller.delete_level(level["id"])
    before = load_state(project)
    run_prepare_levels(project, cloud, lambda *_: None, CancelToken(), logging.getLogger(__name__), force=True)
    assert load_state(project) == before


# ------------------------------------------------------------------------------------------ improved storey detector


def _detector_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, found: list[tuple[float, float]], *, detector: int | None = None,
                      source: str = "detected", edits: bool = False) -> tuple[Path, Path]:
    """Two stored storeys of the current cloud with a preview; detecting again gives the (floor, ceiling) list ``found``."""
    import numpy as np

    from samcloud.dxf import jobs as jobs_module
    from samcloud.dxf.levels import Level
    from samcloud.dxf.state import cloud_stamp

    project = _project(tmp_path, mode="indoor", levels=_auto_levels(1, 2))
    cloud = project / "products" / "classified" / "classified.ply"
    _with_meta(project, source, cloud_stamp(cloud), detector)
    _write_preview(project, cloud)
    np.savez(project / "products/dxf/preview.npz", xyz=np.zeros((3, 3)), cls=np.zeros(3, dtype=np.uint8), scale_factor=1.0)
    if edits:
        history = project / "products/assistant/level_1/edits.json"
        history.parent.mkdir(parents=True)
        history.write_text(json.dumps({"version": 1, "edits": []}), encoding="utf-8")

    class _Alignment:
        tilt_degrees = yaw_degrees = 0.0

        def to_dict(self) -> dict[str, Any]:
            return {"rotation": np.eye(3).tolist()}

    monkeypatch.setattr(jobs_module, "estimate_alignment", lambda *args, **kwargs: _Alignment())
    monkeypatch.setattr(jobs_module, "run_preview", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs_module, "detect_levels", lambda *args, **kwargs: [
        Level(f"level_{index}", str(index), floor, ceiling, 10, 1.0, False) for index, (floor, ceiling) in enumerate(found, 1)])
    return project, cloud


ADDED = [(0.01, 2.4), (3.0, 5.42), (6.0, 8.4)]  # the stored storeys (0.0-2.4, 3.0-5.4) within the tolerance and a new one
MOVED = [(0.0, 2.4), (2.65, 5.4), (6.0, 8.4)]


@pytest.mark.parametrize("detector", [None, LEVELS_DETECTOR_VERSION - 1, "broken"])
def test_storeys_of_an_older_detector_are_detected_again_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, detector: Any) -> None:
    project, cloud = _detector_project(tmp_path, monkeypatch, MOVED, detector=detector)
    jobs = _FakeJobs(project)
    fake_start = jobs.start

    def start(self: Any, action: str, **kwargs: Any) -> _FakeProcess:
        if action != "prepare_levels":
            return fake_start(self, action, **kwargs)
        import logging

        from samcloud.dxf.cancel import CancelToken
        from samcloud.dxf.jobs import run_levels

        jobs.calls.append({"action": action, "level": None})
        run_levels(project, cloud, lambda *_: None, CancelToken(), logging.getLogger(__name__))
        return _FakeProcess(0)

    monkeypatch.setattr(job_runner_module.DxfJobRunner, "start", start)
    result = auto_dxf.run_auto_dxf(project)
    assert result["levels"] == ["level_1", "level_2", "level_3"] and "improved" in result["levels_redetected"]
    state = load_state(project)
    assert state.levels_meta["detector"] == LEVELS_DETECTOR_VERSION
    assert [level["floor_z"] for level in state.previous_levels["levels"]] == [0.0, 3.0]
    jobs.calls.clear()
    assert "levels_redetected" not in auto_dxf.run_auto_dxf(project)  # the version is stored: no endless re-detection
    assert [call["action"] for call in jobs.calls] == ["run_all"] * 3


def test_storeys_renamed_or_moved_by_hand_survive_a_newer_detector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.app.dxf_controller import DxfPageController
    from samcloud.dxf.jobs import levels_redetect_reason

    for number, change in enumerate((lambda c: c.rename_level("level_1", "Keller"), lambda c: c.move_level("level_1", floor_z=0.3))):
        folder = tmp_path / str(number)
        folder.mkdir()
        project, cloud = _detector_project(folder, monkeypatch, MOVED, detector=LEVELS_DETECTOR_VERSION - 1)
        assert "improved" in levels_redetect_reason(project, cloud)
        change(DxfPageController(project))
        stored = load_state(project).levels
        assert levels_redetect_reason(project, cloud) is None and load_state(project).levels == stored


@pytest.mark.parametrize(("options", "found"), [
    ({"detector": LEVELS_DETECTOR_VERSION}, MOVED),
    ({"detector": LEVELS_DETECTOR_VERSION + 1}, MOVED),
    ({"source": "user"}, ADDED),
    ({"edits": True}, MOVED),
    ({"edits": True}, ADDED[:2]),
    ({"edits": True}, ADDED[1:]),
])
def test_current_user_edited_or_assistant_edited_storeys_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict[str, Any], found: list[tuple[float, float]],
) -> None:
    from samcloud.dxf.jobs import levels_redetect_reason

    project, cloud = _detector_project(tmp_path, monkeypatch, found, **options)
    assert levels_redetect_reason(project, cloud) is None


def test_assistant_edits_allow_a_detection_that_only_adds_storeys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from samcloud.dxf.jobs import levels_redetect_reason

    project, cloud = _detector_project(tmp_path, monkeypatch, ADDED, edits=True)
    assert "improved" in levels_redetect_reason(project, cloud)
    state = load_state(project)
    state.alignment = {"rotation": [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]}
    save_state(project, state)
    assert levels_redetect_reason(project, cloud) is None  # the edits' plan frame would turn
    state.alignment = None
    save_state(project, state)
    os.utime(project / "products/dxf/preview.npz", ns=(0, 0))
    assert levels_redetect_reason(project, cloud) is None  # stale preview: the result cannot be predicted


def test_the_page_refreshes_stale_storeys_by_the_same_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import logging

    from samcloud.dxf import jobs as jobs_module
    from samcloud.dxf.cancel import CancelToken

    def refresh(project: Path, cloud: Path, level: str) -> None:
        jobs_module.refresh_stale_levels(project, cloud, level, lambda *_: None, CancelToken(), logging.getLogger(__name__), mode="indoor")

    class _Info:
        mode = "indoor"

    monkeypatch.setattr(jobs_module, "read_las_info", lambda *args, **kwargs: _Info())
    project, cloud = _detector_project(tmp_path / "a", monkeypatch, MOVED)
    started: list[dict[str, Any]] = []
    monkeypatch.setattr(job_runner_module.DxfJobRunner, "start", lambda self, action, **kwargs: started.append(kwargs))
    DxfPageController(project).start_job("run_all", "level_2")
    assert started[0]["refresh_levels"] is True
    refresh(project, cloud, "level_2")
    state = load_state(project)
    assert len(state.levels) == 3 and len(state.previous_levels["levels"]) == 2
    before = state.to_dict()
    refresh(project, cloud, "level_2")
    assert load_state(project).to_dict() == before
    # a storey found below the others moves no id: the chosen one is still the same
    project, cloud = _detector_project(tmp_path / "below", monkeypatch, [(-3.0, -0.6), (0.0, 2.4), (3.0, 5.4)])
    refresh(project, cloud, "level_2")
    assert [(level["id"], level["floor_z"]) for level in load_state(project).levels] == [("level_3", -3.0), ("level_1", 0.0), ("level_2", 3.0)]
    # the id names another storey afterwards: the user chooses again
    project, cloud = _detector_project(tmp_path / "b", monkeypatch, [(0.0, 2.4), (6.0, 8.4)])
    with pytest.raises(ValueError, match="choose the storey"):
        refresh(project, cloud, "level_2")
    # a failed detection keeps the stored storeys usable
    project, cloud = _detector_project(tmp_path / "c", monkeypatch, MOVED)
    monkeypatch.setattr(jobs_module, "detect_levels", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("no points")))
    refresh(project, cloud, "level_2")
    assert load_state(project).levels == _auto_levels(1, 2)


@pytest.mark.parametrize(("found", "logged"), [(ADDED, True), (ADDED[:2], False)])
def test_legacy_storeys_are_kept_and_missing_ones_are_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, found: list[tuple[float, float]], logged: bool,
) -> None:
    from samcloud.dxf.jobs import levels_redetect_reason

    project, cloud = _detector_project(tmp_path, monkeypatch, found)
    state = load_state(project)
    state.levels_meta = None
    state.levels[1]["floor_z"] = 3.02  # not the detector's own output
    save_state(project, state)
    assert levels_redetect_reason(project, cloud) is None
    assert load_state(project).levels == state.levels
    lines = [record.getMessage() for record in caplog.records if "finds 3 storeys, stored are 2" in record.getMessage()]
    assert len(lines) == int(logged)


@pytest.mark.parametrize("ai", [True, False], ids=["AI on", "AI off"])
def test_the_extra_pass_keeps_the_room_type_the_ai_chose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ai: bool) -> None:
    """Runner, CLI and run_all are real (only in-process): the extra pass draws the plan again, does not review again and
    takes the AI's room type from the first pass instead of the script rule or a second paid question."""
    from types import SimpleNamespace

    from samcloud.dxf import jobs as jobs_module
    from samcloud.ortho.vector.room_names import classify_room
    from test_assistant_agent import FakeProvider, say

    project = _project(tmp_path, mode="indoor", levels=_levels("level_1", "level_2"))
    provider = FakeProvider([say(json.dumps({"choice": "Büro", "confidence": 0.9, "reason": "desk"}))] * 2)  # one per level
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("SAMCLOUD_AI_CODECIDE", raising=False)
    monkeypatch.setattr("samcloud.dxf.ai_review.check_active", lambda override, settings: (True, ""))
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda *args: provider)
    monkeypatch.setattr("samcloud.assistant.credentials.load_ai_credentials", lambda: {})

    names: list[tuple[str, str | None]] = []
    reviews: list[tuple[str, bool]] = []

    def plan(_project_dir: Path, _las: Path, level: str, *args: Any, **kwargs: Any) -> None:
        names.append((level, classify_room({"bed", "office"}, 14.0)))

    def review(_project_dir: Path, scope: str, _kind: str, **options: Any) -> dict[str, Any]:
        if options["ai_review"] is not False:
            reviews.append((scope, options["fresh"]))
        status = "skipped" if options["ai_review"] is False else "ok"
        return {"status": status, "line": f"{scope} {status}"}

    for step in ("run_ortho", "run_segment", "run_export", "run_export_ifc"):
        monkeypatch.setattr(jobs_module, step, lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs_module, "run_clean_plan", lambda *args, **kwargs: None)
    monkeypatch.setattr(jobs_module, "run_refine_openings", plan)  # regenerates the plan with the confirmed window
    monkeypatch.setattr(jobs_module, "read_las_info", lambda *args, **kwargs: SimpleNamespace(mode="indoor"))
    monkeypatch.setattr("samcloud.dxf.ai_review.run_review_step", review)
    monkeypatch.setattr("samcloud.dxf.ai_review.stamp_review", lambda *args: None)
    monkeypatch.setattr(auto_dxf, "_needs_adjacent_storeys", lambda _project_dir, level: level == "level_1")

    class InProcess(_FakeProcess):
        def __init__(self, command: list[str], **_options: Any) -> None:
            monkeypatch.setattr(sys, "argv", command[2:])
            jobs_module.main()
            super().__init__(0)

        def poll(self) -> int:
            return 0

    monkeypatch.setattr(job_runner_module.subprocess, "Popen", InProcess)
    result = auto_dxf.run_auto_dxf(project, ai_review=ai, ai_review_fresh=ai)
    assert result["status"] == "completed" and result["levels_updated"] == ["level_1"], result
    kept = "Büro" if ai else "Schlafen"
    assert names == [("level_1", kept), ("level_2", kept), ("level_1", kept)]
    assert reviews == ([("level_1", True), ("level_2", True)] if ai else [])
    assert len(provider.requests) == (2 if ai else 0)  # the extra pass asks nothing again
    report = project / "reports" / "ai_advisor_level_1.json"
    assert report.is_file() is ai
    if ai:
        assert [entry["choice"] for entry in json.loads(report.read_text(encoding="utf-8"))["entries"]] == ["Büro"]


def test_automatic_opus_is_pinned_before_storey_jobs(tmp_path, monkeypatch) -> None:
    from samcloud.assistant import settings
    from samcloud.assistant.providers.base import ModelInfo
    from samcloud.dxf import ai_review

    project = _project(tmp_path, mode="indoor", levels=_levels("level_1", "level_2"))
    selected, discoveries = [], []

    def discover(*args):
        discoveries.append(True)
        return [ModelInfo(f"claude-opus-{len(discoveries) + 5}", created=100)]

    class Jobs(_FakeJobs):
        def start(self, runner, action, las, level=None, **options):
            selected.append((options.pop("ai_provider"), options.pop("ai_model")))
            assert options.pop("ai_review") is True
            return super().start(runner, action, las, level, **options)

    _install(monkeypatch, Jobs(project))
    monkeypatch.setattr(ai_review, "check_active", lambda *_: (True, ""))
    monkeypatch.setattr(settings, "_fetch_models", discover)
    result = auto_dxf.run_auto_dxf(project, ai_review=True, ai_provider="anthropic", ai_model=settings.AUTO_OPUS)
    assert result["status"] == "completed"
    assert len(discoveries) == 1 and selected == [("anthropic", "claude-opus-6")] * 2
