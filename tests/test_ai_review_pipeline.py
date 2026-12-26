# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Automatic AI review inside the DXF/IFC generation (samcloud.dxf.ai_review): indoor run_all step, drone chain step,
automatic stage, CLI flags, project override, token summary line and i18n. The AI itself is always faked."""

from __future__ import annotations

import json
import logging
import os
import pickle
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import samcloud.assistant as assistant_package
from samcloud.dxf import ai_review, jobs
from samcloud.dxf.cancel import CancelToken, Cancelled

LOGGER = logging.getLogger("samcloud.tests.ai_review_pipeline")
LEVEL = "level_1"


# ----------------------------------------------------------------------------------------------- fakes / helpers


def _report(**values: Any) -> dict[str, Any]:
    base = {
        "status": "ok",
        "reason": "",
        "provider": "claude_code",
        "model": "claude-sonnet-5-5",
        "scope": LEVEL,
        "turns": 3,
        "applied_edits": 5,
        "rejected_edits": 1,
        "input_tokens": 79040,
        "output_tokens": 5272,
        "cache_read_tokens": 61000,
        "cache_write_tokens": 0,
        "cost_usd": 0.31,
        "seconds": 142.0,
        "summary": "2 walls straightened",
    }
    base.update(values)
    return base


class FakeReview(types.ModuleType):
    """Stands in for samcloud.assistant.review (worker module) with a scripted run_review."""

    def __init__(
        self,
        *,
        active: tuple[bool, str] = (True, ""),
        result: Any = None,
        hint: str | None = None,
    ) -> None:
        super().__init__("samcloud.assistant.review")
        self.active = active
        self.result = result if result is not None else _report()
        self.hint = hint
        self.calls: list[dict[str, Any]] = []
        self.on_run: Any = None

    def review_settings_active(
        self, settings: Any = None, creds: Any = None
    ) -> tuple[bool, str]:
        return self.active

    def setup_hint(self, settings: Any, creds: Any) -> str | None:
        return self.hint

    def run_review(
        self,
        project_dir: Path,
        scope: str,
        *,
        kind: str,
        settings: Any = None,
        creds: Any = None,
        logger: Any = print,
        progress: Any = None,
    ) -> Any:
        self.calls.append(
            {
                "project": Path(project_dir),
                "scope": scope,
                "kind": kind,
                "settings": settings,
            }
        )
        if progress is not None:
            progress(0.5, "Checking object 3/7")
        if self.on_run is not None:
            self.on_run(Path(project_dir), scope)
        if isinstance(self.result, BaseException):
            raise self.result
        return SimpleNamespace(to_dict=lambda: dict(self.result))


@pytest.fixture
def fake_review(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeReview:
    """Fake worker module, review step allowed (the suite switches it off by default), APPDATA in the test folder."""
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW_STEP", raising=False)
    for name in ("SAMCLOUD_AI_REVIEW", "SAMCLOUD_AI_PROVIDER", "SAMCLOUD_AI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    fake = FakeReview()
    monkeypatch.setitem(sys.modules, "samcloud.assistant.review", fake)
    monkeypatch.setattr(assistant_package, "review", fake, raising=False)
    return fake


def _state() -> SimpleNamespace:
    return SimpleNamespace(
        mode_override=None,
        segment_source="combined",
        levels=[
            {
                "id": LEVEL,
                "name": "EG",
                "floor_z": 0.0,
                "ceiling_z": 2.5,
                "checked": True,
            }
        ],
    )


def _configure_indoor(
    monkeypatch: pytest.MonkeyPatch, calls: list[str], status: str = "missing"
) -> None:
    monkeypatch.setattr(jobs, "load_state", lambda _project: _state())
    monkeypatch.setattr(
        jobs, "read_las_info", lambda *_a, **_k: SimpleNamespace(mode="indoor")
    )
    monkeypatch.setattr(jobs, "preview_status", lambda *_a: "ok")
    monkeypatch.setattr(
        jobs,
        "workflow_step_status",
        lambda *_a: {"ortho": status, "segment": status, "clean_plan": status},
    )
    monkeypatch.setattr(jobs, "refine_openings_status", lambda *_a: "missing")
    monkeypatch.setattr(jobs, "ifc_export_status", lambda *_a: "missing")
    for name, label in (
        ("run_ortho", "ortho"),
        ("run_segment", "segment"),
        ("run_clean_plan", "clean_plan"),
        ("run_refine_openings", "refine"),
        ("run_export", "export"),
        ("run_export_ifc", "export_ifc"),
    ):
        monkeypatch.setattr(
            jobs, name, lambda *_a, _label=label, **_k: calls.append(_label)
        )


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    (project / "reports").mkdir(parents=True)
    return project


def _metrics(project: Path) -> dict[str, Any]:
    return json.loads(jobs.dxf_run_metrics_path(project).read_text(encoding="utf-8"))


class _Logs(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def _logger() -> tuple[logging.Logger, _Logs]:
    logger = logging.getLogger(f"samcloud.tests.ai_review.{time.monotonic_ns()}")
    logger.setLevel(logging.INFO)
    handler = _Logs()
    logger.addHandler(handler)
    return logger, handler


# ----------------------------------------------------------------------------------------------- indoor run_all


def test_indoor_review_runs_after_refine_and_before_the_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    project = _project(tmp_path)
    calls: list[str] = []
    _configure_indoor(monkeypatch, calls)
    fake_review.on_run = lambda *_: calls.append("review")
    stages: list[str] = []
    logger, logs = _logger()
    jobs.run_all(
        project,
        project / "c.las",
        LEVEL,
        lambda _f, stage: stages.append(stage),
        CancelToken(),
        logger,
        mode="indoor",
    )
    assert calls == [
        "ortho",
        "segment",
        "clean_plan",
        "refine",
        "review",
        "export",
        "export_ifc",
    ]
    assert (
        fake_review.calls[0]["scope"] == LEVEL
        and fake_review.calls[0]["kind"] == "indoor"
    )
    assert any(
        stage.startswith("Step 5/7: AI review – Checking object 3/7")
        for stage in stages
    )
    metrics = _metrics(project)
    assert metrics["status"] == "completed" and "AI review" in metrics["step_seconds"]
    review = metrics["ai_review"]
    assert (
        review["status"] == "ok"
        and review["applied_edits"] == 5
        and review["input_tokens"] == 79040
    )
    assert review["line"].startswith(
        "AI review (Claude (subscription), claude-sonnet-5-5): 3 turns, 5 changes applied, 1 rejected"
    )
    assert logs.lines[-1] == review["line"]  # the token summary ends the job log


def test_indoor_review_failure_never_fails_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    project = _project(tmp_path)
    calls: list[str] = []
    _configure_indoor(monkeypatch, calls)
    fake_review.result = RuntimeError("provider exploded")
    jobs.run_all(
        project,
        project / "c.las",
        LEVEL,
        lambda *_: None,
        CancelToken(),
        LOGGER,
        mode="indoor",
    )
    assert calls[-2:] == ["export", "export_ifc"]
    review = _metrics(project)["ai_review"]
    assert review["status"] == "failed" and "provider exploded" in review["reason"]
    assert "failed" in review["line"] and "without AI changes" in review["line"]


def test_indoor_review_inactive_is_skipped_with_reason_and_setup_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    project = _project(tmp_path)
    calls: list[str] = []
    _configure_indoor(monkeypatch, calls)
    fake_review.active = (False, "Ollama not reachable")
    fake_review.hint = "Modell fehlt: `ollama pull qwen3.5:27b`"
    jobs.run_all(
        project,
        project / "c.las",
        LEVEL,
        lambda *_: None,
        CancelToken(),
        LOGGER,
        mode="indoor",
    )
    assert fake_review.calls == [] and calls[-2:] == ["export", "export_ifc"]
    review = _metrics(project)["ai_review"]
    assert review["status"] == "skipped" and review["hint"] == fake_review.hint
    assert (
        "Ollama not reachable" in review["reason"]
        and "ollama pull qwen3.5:27b" in review["line"]
    )


def test_cli_flag_ai_review_0_switches_the_review_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    project = _project(tmp_path)
    calls: list[str] = []
    _configure_indoor(monkeypatch, calls)
    jobs.run_all(
        project,
        project / "c.las",
        LEVEL,
        lambda *_: None,
        CancelToken(),
        LOGGER,
        mode="indoor",
        ai_review=False,
    )
    assert fake_review.calls == []
    assert "--ai-review 0" in _metrics(project)["ai_review"]["reason"]
    args = SimpleNamespace(
        ai_review="1", ai_provider="claude_code", ai_model="claude-sonnet-5-5"
    )
    assert jobs._cli_review_kwargs(args) == {
        "ai_review": True,
        "ai_provider": "claude_code",
        "ai_model": "claude-sonnet-5-5",
    }
    assert (
        jobs._cli_review_kwargs(
            SimpleNamespace(ai_review=None, ai_provider=None, ai_model=None)
        )
        == {}
    )


def test_review_edits_reach_the_dxf_and_the_ifc_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    """With a fresh plan and fresh exports, an edit written by the review makes both exports run again."""
    project = _project(tmp_path)
    calls: list[str] = []
    _configure_indoor(monkeypatch, calls, status="ok")
    ortho = project / "products" / "dxf" / LEVEL / "ortho"
    ortho.mkdir(parents=True)
    (ortho / "result.json").write_text("{}", encoding="utf-8")
    plan = ortho / "plan_model.json"
    plan.write_text('{"walls": 1}', encoding="utf-8")
    export = project / "products" / "dxf" / "export"
    export.mkdir(parents=True)
    exported = export / f"{jobs.sanitize_dxf_name(project.name)}_EG_clean.dxf"
    time.sleep(0.02)
    exported.write_text("dxf", encoding="utf-8")
    monkeypatch.setattr(jobs, "refine_openings_status", lambda *_a: "fresh")
    state = {"ifc_plan": plan.read_bytes()}
    monkeypatch.setattr(
        jobs,
        "ifc_export_status",
        lambda *_a: "fresh" if plan.read_bytes() == state["ifc_plan"] else "stale",
    )
    import samcloud.dxf.writer3d as writer3d

    monkeypatch.setattr(writer3d, "dxf3d_is_current", lambda *_a: True)

    # without a review edit everything is up to date
    fake_review.result = _report(applied_edits=0, status="no_changes")
    jobs.run_all(
        project,
        project / "c.las",
        LEVEL,
        lambda *_: None,
        CancelToken(),
        LOGGER,
        mode="indoor",
        language=None,
    )
    assert calls == []

    def edit(
        project_dir: Path, scope: str
    ) -> None:  # what History.accept does: edits.json + the edited plan_model.json
        assistant = project_dir / "products" / "assistant" / scope
        assistant.mkdir(parents=True, exist_ok=True)
        time.sleep(0.02)
        (assistant / "edits.json").write_text(
            json.dumps({"edits": [{"id": "e1", "status": "active"}]}), encoding="utf-8"
        )
        plan.write_text('{"walls": 2}', encoding="utf-8")

    fake_review.on_run = edit
    fake_review.result = _report()
    jobs.run_all(
        project,
        project / "c.las",
        LEVEL,
        lambda *_: None,
        CancelToken(),
        LOGGER,
        mode="indoor",
        ai_review=True,
    )
    assert calls == ["export", "export_ifc"]


def test_up_to_date_plan_is_not_reviewed_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    project = _project(tmp_path)
    ortho = project / "products" / "dxf" / LEVEL / "ortho"
    ortho.mkdir(parents=True)
    (ortho / "plan_model.json").write_text("{}", encoding="utf-8")
    calls: list[str] = []
    _configure_indoor(monkeypatch, calls)
    monkeypatch.setattr(
        ai_review,
        "resolve_settings",
        lambda **_k: SimpleNamespace(
            provider="claude_code", model="claude-sonnet-5-5", review_timeout_s=60
        ),
    )
    jobs.run_all(
        project,
        project / "c.las",
        LEVEL,
        lambda *_: None,
        CancelToken(),
        LOGGER,
        mode="indoor",
    )
    assert len(fake_review.calls) == 1
    jobs.run_all(
        project,
        project / "c.las",
        LEVEL,
        lambda *_: None,
        CancelToken(),
        LOGGER,
        mode="indoor",
    )
    assert (
        len(fake_review.calls) == 1
    )  # same plan, same provider/model: skipped as up to date
    assert _metrics(project)["ai_review"]["status"] == "skipped"
    jobs.run_all(
        project,
        project / "c.las",
        LEVEL,
        lambda *_: None,
        CancelToken(),
        LOGGER,
        mode="indoor",
        force=True,
    )
    assert len(fake_review.calls) == 2


def test_outdoor_run_all_has_no_review_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    project = _project(tmp_path)
    calls: list[str] = []
    _configure_indoor(monkeypatch, calls)
    monkeypatch.setattr(
        jobs, "read_las_info", lambda *_a, **_k: SimpleNamespace(mode="outdoor")
    )
    jobs.run_all(
        project,
        project / "c.las",
        None,
        lambda *_: None,
        CancelToken(),
        LOGGER,
        mode="outdoor",
    )
    assert fake_review.calls == [] and "ai_review" not in _metrics(project)


def test_limit_text_names_the_provider_default_or_the_explicit_value() -> None:
    final = 600
    ollama = ai_review._limit_text(
        SimpleNamespace(
            provider="ollama", review_seconds_per_object=0, review_final_turn_s=final
        )
    )
    cloud = ai_review._limit_text(
        SimpleNamespace(
            provider="claude_code",
            review_seconds_per_object=0,
            review_final_turn_s=final,
        )
    )
    explicit = ai_review._limit_text(
        SimpleNamespace(
            provider="ollama", review_seconds_per_object=45, review_final_turn_s=final
        )
    )
    assert (
        ollama == "time limit = objects x 180 s (provider default) + final turn 600 s"
    )
    assert cloud == "time limit = objects x 180 s (provider default) + final turn 600 s"
    assert explicit == "time limit = objects x 45 s + final turn 600 s"
    assert "no total time limit" not in ollama + cloud + explicit


# ----------------------------------------------------------------------------------------------- the step itself


def test_watchdog_abandons_a_hanging_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    release = threading.Event()
    fake_review.on_run = lambda *_: release.wait(10)
    monkeypatch.setattr(ai_review, "GRACE_SECONDS", 0.0)
    monkeypatch.setattr(
        ai_review,
        "resolve_settings",
        lambda **_k: SimpleNamespace(
            provider="ollama", model="m", review_timeout_s=0.3
        ),
    )
    started = time.monotonic()
    report = ai_review.run_review_step(
        tmp_path, LEVEL, "indoor", logger=lambda _t: None, poll_seconds=0.05
    )
    release.set()
    assert time.monotonic() - started < 5
    assert report["status"] == "failed" and report["reason"].startswith("timeout")


def test_cancel_during_the_review_raises_cancelled(
    tmp_path: Path, fake_review: FakeReview
) -> None:
    release = threading.Event()
    fake_review.on_run = lambda *_: release.wait(10)
    token = CancelToken()
    threading.Timer(0.2, token.cancel).start()
    with pytest.raises(Cancelled):
        ai_review.run_review_step(
            tmp_path,
            LEVEL,
            "indoor",
            logger=lambda _t: None,
            cancel_check=token.is_cancelled,
            poll_seconds=0.05,
        )
    release.set()


def test_missing_worker_module_skips_with_the_unavailable_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW_STEP", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setitem(sys.modules, "samcloud.assistant.review", None)  # import fails
    report = ai_review.run_review_step(
        tmp_path, LEVEL, "indoor", logger=lambda _t: None, provider="ollama"
    )
    assert (
        report["status"] == "skipped" and ai_review.UNAVAILABLE_TEXT in report["reason"]
    )


def test_test_suite_switch_keeps_the_step_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert os.environ.get("SAMCLOUD_AI_REVIEW_STEP") == "0"
    assert ai_review.effective_override(None) is False
    assert ai_review.effective_override(True) is True
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW_STEP")
    monkeypatch.setenv("SAMCLOUD_AI_REVIEW", "1")
    assert ai_review.effective_override(None) is True


def test_project_override_and_cli_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    project = tmp_path / "p"
    project.mkdir()
    (project / "project.samcloud.yml").write_text(
        "settings:\n  workflow:\n    auto_dxf: true\n    ai_review:\n      enabled: true\n      provider: claude_code\n      model: claude-sonnet-5-5\n",
        encoding="utf-8",
    )
    assert ai_review.project_override(project) == {
        "enabled": True,
        "provider": "claude_code",
        "model": "claude-sonnet-5-5",
    }
    settings = ai_review.resolve_settings(project_dir=project)
    assert (settings.provider, settings.model) == ("claude_code", "claude-sonnet-5-5")
    assert (
        ai_review.resolve_settings(
            provider="ollama", model="qwen3.5:27b", project_dir=project
        ).model
        == "qwen3.5:27b"
    )
    monkeypatch.setenv("SAMCLOUD_AI_PROVIDER", "ollama")
    monkeypatch.setenv("SAMCLOUD_AI_MODEL", "qwen3.5:27b")
    env_settings = ai_review.resolve_settings(project_dir=project)
    assert (env_settings.provider, env_settings.model) == ("ollama", "qwen3.5:27b")
    monkeypatch.delenv("SAMCLOUD_AI_PROVIDER")
    monkeypatch.delenv("SAMCLOUD_AI_MODEL")
    ai_review.run_review_step(project, LEVEL, "indoor", logger=lambda _t: None)
    used = fake_review.calls[-1]["settings"]
    assert (used.provider, used.model, used.auto_review, used.enabled) == (
        "claude_code",
        "claude-sonnet-5-5",
        True,
        True,
    )
    assert ai_review.run_override(None, project) is True
    (project / "project.samcloud.yml").write_text(
        "settings:\n  workflow:\n    ai_review: false\n", encoding="utf-8"
    )
    assert ai_review.run_override(None, project) is False
    assert ai_review.project_override(tmp_path / "missing") == {}


def test_project_override_and_resolve_settings_include_effort_chat_photos_apply_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    for name in ("SAMCLOUD_AI_PROVIDER", "SAMCLOUD_AI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    project = tmp_path / "p"
    project.mkdir()
    (project / "project.samcloud.yml").write_text(
        "settings:\n  workflow:\n    ai_review:\n      provider: claude_code\n      model: claude-sonnet-5-5\n"
        "      effort: high\n      chat_photos: false\n      apply_mode: auto\n",
        encoding="utf-8",
    )
    override = ai_review.project_override(project)
    assert override["effort"] == "high"
    assert override["chat_photos"] is False
    assert override["apply_mode"] == "auto"
    settings = ai_review.resolve_settings(project_dir=project)
    assert (settings.provider, settings.model) == ("claude_code", "claude-sonnet-5-5")
    assert (settings.effort, settings.chat_photos, settings.apply_mode) == (
        "high",
        False,
        "auto",
    )
    # effort / chat_photos / apply_mode stay the project's choice even with a CLI provider / model override
    overridden = ai_review.resolve_settings(
        provider="ollama", model="qwen3.5:27b", project_dir=project
    )
    assert (overridden.provider, overridden.model) == ("ollama", "qwen3.5:27b")
    assert (overridden.effort, overridden.chat_photos, overridden.apply_mode) == (
        "high",
        False,
        "auto",
    )


def test_normalize_effort_and_apply_mode_helpers() -> None:
    from samcloud.assistant.settings import normalize_apply_mode, normalize_effort

    assert normalize_apply_mode("JA") == "yes"
    assert normalize_apply_mode("nein") == "no"
    assert normalize_apply_mode("Auto") == "auto"
    assert normalize_apply_mode(None) == "" and normalize_apply_mode("junk") == ""
    assert normalize_effort(None) == "" and normalize_effort("  HIGH ") == "high"


def test_job_runner_passes_the_review_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.dxf import job_runner

    commands: list[list[str]] = []

    class FakePopen:
        def __init__(self, command: list[str], **_kwargs: Any) -> None:
            commands.append(command)

    monkeypatch.setattr(job_runner.subprocess, "Popen", FakePopen)
    runner = job_runner.DxfJobRunner(tmp_path)
    monkeypatch.setattr(runner, "is_running", lambda: False)
    runner.start(
        "run_all",
        las=tmp_path / "c.las",
        level=LEVEL,
        ai_review=True,
        ai_provider="claude_code",
        ai_model="claude-sonnet-5-5",
    )
    command = commands[-1]
    assert command[command.index("--ai-review") + 1] == "1"
    assert command[command.index("--ai-provider") + 1] == "claude_code"
    assert command[command.index("--ai-model") + 1] == "claude-sonnet-5-5"
    runner.start("run_all", las=tmp_path / "c.las", level=LEVEL)
    assert "--ai-review" not in commands[-1] and "--ai-provider" not in commands[-1]
    runner.start("export", las=tmp_path / "c.las", level=LEVEL, ai_review=False)
    assert "--ai-review" not in commands[-1]


# ----------------------------------------------------------------------------------------------- summary line


def test_summary_line_english_and_german(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _report()
    line = ai_review.format_summary_line(report)
    assert line == (
        "AI review (Claude (subscription), claude-sonnet-5-5): 3 turns, 5 changes applied, 1 rejected · "
        "145,312 tokens (in 79,040 / out 5,272, cache 61,000) · ≈ $0.31 · 2 min 22 s"
    )
    from conftest import use_language

    use_language(monkeypatch, "de")
    german = ai_review.format_summary_line(report)
    assert german == (
        "KI-Prüfung (Claude (Abo), claude-sonnet-5-5): 3 Runden, 5 Änderungen übernommen, 1 verworfen · "
        "145 312 Tokens (in 79 040 / out 5 272, Cache 61 000) · ≈ $0.31 · 2 min 22 s"
    )
    local = ai_review.format_summary_line(
        _report(
            provider="ollama", model="qwen3.5:27b", cost_usd=None, cache_read_tokens=0
        )
    )
    assert (
        "Ollama (lokal), qwen3.5:27b" in local
        and "· lokal ·" in local
        and "Cache" not in local
        and "$" not in local
    )


def test_summary_line_with_object_counts_and_unknown_cost() -> None:
    report = _report(
        provider="anthropic",
        cost_usd=None,
        elements_total=42,
        elements_checked=40,
        elements_unchecked=2,
        geometry_fixed=3,
        type_changed=2,
        deleted=1,
        added=0,
        photos_used=12,
    )
    line = ai_review.format_summary_line(report)
    assert (
        "40 objects checked, 3 geometry fixed, 2 type changed, 1 deleted, 0 added, 12 photos (2 not checked)"
        in line
    )
    assert "cost unknown" in line and "Claude (API key)" in line
    with_ideas = _report(
        suggestions=[
            {"element_id": "wall_9", "text": "add the missing door"},
            "check the stair",
        ]
    )
    assert "· 2 suggestions ·" in ai_review.format_summary_line(with_ideas)
    assert ai_review.suggestions(with_ideas) == [
        "wall_9: add the missing door",
        "check the stair",
    ]
    assert (
        ai_review.format_summary_line(_report(status="skipped", reason="no model"))
        == "AI review skipped: no model"
    )
    assert ai_review.format_summary_line(None) == ""


def test_changed_elements_and_latest_reviews(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    first = _report(seconds=1)
    second = _report(
        seconds=2,
        elements=[
            {
                "id": "wall_3",
                "action": "geometry_fixed",
                "before": "len 3.10 m",
                "after": "len 3.02 m",
                "reason": "point cloud edge",
            },
            {
                "id": "obj_7",
                "action": "type_changed",
                "before": "table",
                "after": "wardrobe",
                "reason": "photo 12",
            },
            {"id": "wall_4", "action": "ok", "before": None, "after": None},
        ],
    )
    (reports / "ai_review_level_1.json").write_text(
        json.dumps([first, second]), encoding="utf-8"
    )
    (reports / "ai_review_site.json").write_text(
        json.dumps({"runs": [first]}), encoding="utf-8"
    )
    (reports / "ai_review_stamp.json").write_text("{}", encoding="utf-8")
    latest = ai_review.latest_reviews(tmp_path)
    assert list(latest) == ["level_1", "site"] and latest["level_1"]["seconds"] == 2
    changes = ai_review.changed_elements(latest["level_1"])
    assert [(row["id"], row["before"], row["after"]) for row in changes] == [
        ("wall_3", "len 3.10 m", "len 3.02 m"),
        ("obj_7", "table", "wardrobe"),
    ]
    assert changes[1]["reason"] == "photo 12"
    assert ai_review.latest_review(tmp_path, "level_9") is None


# ----------------------------------------------------------------------------------------------- automatic stage


def test_auto_dxf_collects_the_review_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.engine import auto_dxf

    project = tmp_path / "proj"
    reports = project / "reports"
    reports.mkdir(parents=True)
    (reports / "run_summary.txt").write_text(
        "Run summary\nall good\n", encoding="utf-8"
    )
    runs = [
        {
            "level": "level_1",
            "status": "completed",
            "ai_review": {**_report(), "line": "line one"},
        },
        {
            "level": "level_2",
            "status": "completed",
            "ai_review": {**_report(status="skipped"), "line": "line two"},
        },
    ]
    result: dict[str, Any] = {}
    auto_dxf._collect_reviews(result, runs, project)
    assert (
        result["ai_review_lines"] == ["line one", "line two"]
        and result["ai_review"][0]["level"] == "level_1"
    )
    summary = (reports / "run_summary.txt").read_text(encoding="utf-8")
    assert (
        "INFO [AI review] line one" in summary
        and "INFO [AI review] line two" in summary
    )
    auto_dxf._collect_reviews(
        {}, [{"level": "x"}], project
    )  # a later run without review removes the old lines
    assert "[AI review]" not in (reports / "run_summary.txt").read_text(
        encoding="utf-8"
    )


def test_auto_dxf_progress_shows_the_review(tmp_path: Path) -> None:
    from samcloud.app.processing import display_progress_text
    from samcloud.engine import auto_dxf

    progress = tmp_path / "progress.json"
    tick = auto_dxf._review_ticker(progress, "level_1 (1/2)")
    tick("Step 5/7: AI review – Checking object 3/7")
    assert (
        json.loads(progress.read_text(encoding="utf-8"))["detail"]
        == "level_1 (1/2): AI review"
    )
    tick("Step 6/7: Export DXF – starting")
    assert json.loads(progress.read_text(encoding="utf-8"))["detail"] == "level_1 (1/2)"
    assert (
        display_progress_text("level_1 (1/2): AI review")
        == "level_1 (1/2): AI is reviewing and improving …"
    )
    assert display_progress_text("AI review") == "AI is reviewing and improving …"


def test_auto_dxf_passes_the_per_run_choice(tmp_path: Path) -> None:
    from samcloud.engine import auto_dxf

    seen: list[dict[str, Any]] = []

    class Runner:
        def start(self, action: str, **kwargs: Any) -> Any:
            seen.append({"action": action, **kwargs})
            return SimpleNamespace(wait=lambda: 0)

    auto_dxf._run_job(
        Runner(),
        "run_all",
        tmp_path / "c.las",
        "indoor",
        "combined",
        LEVEL,
        review={"ai_review": True, "ai_provider": "ollama", "ai_model": None},
    )
    assert (
        seen[-1]["ai_review"] is True
        and seen[-1]["ai_provider"] == "ollama"
        and "ai_model" not in seen[-1]
    )
    auto_dxf._run_job(
        Runner(),
        "prepare_levels",
        tmp_path / "c.las",
        "indoor",
        "combined",
        None,
        review={"ai_review": True},
    )
    assert "ai_review" not in seen[-1]


# ----------------------------------------------------------------------------------------------- drone chain


def test_drone_steps_put_the_review_between_scene_and_export() -> None:
    from samcloud.drone import env_job, run_environment as env

    assert (
        env.STEPS.index("scene")
        < env.STEPS.index("ai_review")
        < env.STEPS.index("export")
    )
    assert (
        env.DEPENDENCIES["ai_review"] == ("scene",)
        and "ai_review" in env.DEPENDENCIES["export"]
    )
    assert tuple(env_job.ENVIRONMENT_STEPS) == tuple(env.STEPS)
    assert "--steps" in env_job.build_command("p", False, steps="ai_review,export")


def _stub_chain(monkeypatch: pytest.MonkeyPatch, executed: list[str]) -> Any:
    from samcloud.drone import run_environment as env

    def stub(name: str) -> Any:
        def handler(
            project: Any, out: Path, cfg: Any, cache: Path, **_k: Any
        ) -> dict[str, Any]:
            executed.append(name)
            env._dump(cache / f"{name}.pkl", {"step": name})
            return {"step": name}

        return handler

    handlers = {name: stub(name) for name in env.HANDLERS}
    monkeypatch.setattr(env, "HANDLERS", handlers)
    monkeypatch.setattr(
        env,
        "_step_export",
        lambda project, out, cfg, cache, cad_only=False: (
            executed.append("export_cad_only" if cad_only else "export"),
            {"cad_only": cad_only},
        )[1],
    )
    monkeypatch.setattr(
        env, "_step_report", lambda *a, **k: (executed.append("report"), {})[1]
    )
    monkeypatch.setattr(env, "_apply_boundary", lambda *a, **k: None)
    return env


def test_drone_chain_runs_review_and_rebuilds_the_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    executed: list[str] = []
    env = _stub_chain(monkeypatch, executed)
    fake_review.on_run = lambda *_: executed.append("review")
    fake_review.result = _report(scope="site", applied_edits=2)
    rebuilt: list[bool] = []
    monkeypatch.setattr(
        env,
        "build_scene_outputs",
        lambda project, cfg, cache: (rebuilt.append(True), ("scene", "dxf", []))[1],
    )
    project = tmp_path / "drone"
    project.mkdir()
    result = env.run_environment(project, config={}, resume=False)
    assert executed.index("scene") < executed.index("review") < executed.index("export")
    assert (
        fake_review.calls[0]["scope"] == "site"
        and fake_review.calls[0]["kind"] == "outdoor"
    )
    assert rebuilt == [True]
    with (project / "products" / "environment" / "cache" / "scene.pkl").open(
        "rb"
    ) as fh:
        assert pickle.load(fh) == {"scene": "scene", "dxf": "dxf", "qa": []}
    step = result["steps"]["ai_review"]
    assert (
        step["status"] == "done"
        and step["outputs"]["applied_edits"] == 2
        and step["outputs"]["scene_rebuilt"] is True
    )
    assert step["outputs"]["line"].startswith("AI review (Claude (subscription)")


def test_drone_review_failure_and_cad_only_never_block_the_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    executed: list[str] = []
    env = _stub_chain(monkeypatch, executed)
    fake_review.result = RuntimeError("model gone")
    project = tmp_path / "drone"
    project.mkdir()
    result = env.run_environment(project, config={}, resume=False)
    assert (
        result["steps"]["ai_review"]["outputs"]["status"] == "failed"
        and "export" in executed
    )
    executed.clear()
    calls_before = len(fake_review.calls)
    result = env.run_environment(
        project, config={}, steps="scene,export,qa", cad_only=True
    )  # the fast run after a chat edit
    assert len(fake_review.calls) == calls_before  # no review in a cad-only run
    assert (
        result["steps"]["ai_review"]["outputs"]["status"] == "skipped"
        and "export_cad_only" in executed
    )
    executed.clear()
    result = env.run_environment(project, config={}, steps="ai_review", ai_review=False)
    assert result["steps"]["ai_review"]["outputs"]["status"] == "skipped" and executed[
        :1
    ] == ["export"]


def test_drone_resume_reexports_after_a_review_that_changed_the_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    executed: list[str] = []
    env = _stub_chain(monkeypatch, executed)
    monkeypatch.setattr(
        env, "build_scene_outputs", lambda project, cfg, cache: ("scene", "dxf", [])
    )
    project = tmp_path / "drone"
    project.mkdir()
    out = project / "products" / "environment"
    out.mkdir(parents=True)
    # a chain finished before the review step existed: every old step done
    old = {
        name: {"status": "done", "seconds": 0}
        for name in env.STEPS
        if name != "ai_review"
    }
    (out / "state.json").write_text(json.dumps({"steps": old}), encoding="utf-8")
    for name in old:
        env._dump(out / "cache" / f"{name}.pkl", {"step": name})
    fake_review.result = _report(scope="site", applied_edits=1)
    env.run_environment(project, config={}, resume=True)
    assert executed == [
        "export",
        "qa",
        "report",
    ]  # the review changed the scene: export / qa run again


# ----------------------------------------------------------------------------------------------- i18n


def _flat(data: Any, prefix: str = "") -> set[str]:
    if not isinstance(data, dict):
        return {prefix}
    keys: set[str] = set()
    for key, value in data.items():
        keys |= _flat(value, f"{prefix}.{key}" if prefix else key)
    return keys


def test_review_locale_keys_exist_in_german_and_english() -> None:
    root = Path(__file__).resolve().parents[1] / "samcloud" / "app" / "locales"
    german = _flat(
        json.loads((root / "de" / "ai_review.json").read_text(encoding="utf-8"))
    )
    english = _flat(
        json.loads((root / "en" / "ai_review.json").read_text(encoding="utf-8"))
    )
    assert german == english
    for key in (
        "provider.claude_code",
        "provider.anthropic",
        "line.ok",
        "line.objects",
        "progress",
        "progress_object",
        "settings.auto_review",
        "settings.oauth_token",
        "settings.oauth_hint",
        "settings.oauth_saved",
        "settings.no_vision",
        "settings.use_recommended",
        "page.title",
        "page.choice",
        "page.undo_hint",
        "page.changes",
    ):
        assert key in german
    for language in ("de", "en"):
        dxf = json.loads((root / language / "dxf.json").read_text(encoding="utf-8"))
        assert (
            dxf["stage"]["step_names"]["ai_review"]
            and dxf["compute"]["env_steps"]["ai_review"]
        )
    de = json.loads((root / "de" / "ai_review.json").read_text(encoding="utf-8"))
    assert (
        de["provider"]["claude_code"] == "Claude (Abo)"
        and de["provider"]["anthropic"] == "Claude (API-Key)"
    )
    assert de["settings"]["oauth_saved"] == "Token gespeichert"


def test_logging_never_breaks_on_a_legacy_console() -> None:
    seen: list[str] = []

    def cp1252_console(text: str) -> None:
        text.encode("cp1252")  # raises for the approx sign
        seen.append(text)

    log = ai_review.safe_logger(cp1252_console)
    log("AI review \u2248 $0.31")
    assert seen == ["AI review ? $0.31"]
    ai_review.safe_logger(lambda _t: (_ for _ in ()).throw(OSError("closed")))(
        "x"
    )  # swallowed


def test_no_total_time_limit_by_default_only_a_hang_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_review: FakeReview
) -> None:
    assert ai_review.review_timeout(SimpleNamespace(review_timeout_s=0)) is None
    assert ai_review.review_timeout(SimpleNamespace()) is None
    assert ai_review.review_timeout(SimpleNamespace(review_timeout_s=600)) == 600
    # a long review that keeps reporting progress is never cut off
    monkeypatch.setattr(ai_review, "STALL_SECONDS", 0.4)
    monkeypatch.setattr(
        ai_review,
        "resolve_settings",
        lambda **_k: SimpleNamespace(provider="ollama", model="m", review_timeout_s=0),
    )
    # the GPU release before the review (gc + nvidia-smi, slow in a long test session) is not review silence:
    # a deterministic stand-in longer than the hang guard proves it does not count
    monkeypatch.setattr(ai_review, "prepare_gpu", lambda *_a, **_k: time.sleep(0.6))

    def busy(_project: Path, _scope: str) -> None:
        pass

    fake_review.on_run = busy
    original = fake_review.run_review

    def slow_review(project_dir: Path, scope: str, **kwargs: Any) -> Any:
        for index in range(8):
            time.sleep(0.15)
            kwargs["progress"](index / 8, f"Objekt {index + 1}/8")
        return original(project_dir, scope, **kwargs)

    monkeypatch.setattr(fake_review, "run_review", slow_review)
    report = ai_review.run_review_step(
        tmp_path, LEVEL, "indoor", logger=lambda _t: None, poll_seconds=0.05
    )
    assert report["status"] == "ok"
    # a review without any sign of life is abandoned by the hang guard
    release = threading.Event()
    monkeypatch.setattr(fake_review, "run_review", lambda *_a, **_k: release.wait(10))
    report = ai_review.run_review_step(
        tmp_path, LEVEL, "indoor", logger=lambda _t: None, poll_seconds=0.05
    )
    release.set()
    assert report["status"] == "failed" and "hang guard" in report["reason"]


def test_time_limit_and_actual_time_in_the_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        ai_review.format_duration(8160) == "2 h 16 min"
        and ai_review.format_duration(262) == "4 min 22 s"
    )
    assert ai_review.format_duration(42) == "42 s"
    report = _report(seconds=262, elements_total=126, time_limit_s=8160)
    assert (
        "4 min 22 s (max. 2 h 16 min for 126 objects)"
        in ai_review.format_summary_line(report)
    )
    from conftest import use_language

    use_language(monkeypatch, "de")
    assert (
        "4 min 22 s (max. 2 h 16 min für 126 Objekte)"
        in ai_review.format_summary_line(report)
    )
    assert "max." not in ai_review.format_summary_line(_report(seconds=262))
