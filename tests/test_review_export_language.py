# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The AI review's export after its edits writes the DXF in the language of the run's final export, and the label
check compares with the language asked for the export (not the UI language).  No GPU, no real project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from samcloud.assistant.quality import indoor as Q
from samcloud.dxf import ai_review, jobs
from test_assistant_quality_indoor import LEVEL, _write_dxf, ctx_of, make_plan


def _fake_exports(project: Path, plan: Any, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """``jobs.run_export`` that writes the DXF and records the manifest like the real one; IFC export a no-op."""
    import samcloud.app.dxf_controller as controller

    calls: list[dict[str, Any]] = []
    las = project / "cloud.las"
    las.write_bytes(b"")

    def run_export(project_dir: Path, source: Path, level_id: str, *_args: Any, language: str | None = None,
                   **kwargs: Any) -> None:
        calls.append({"language": language, **kwargs})
        export_dir = Path(project_dir) / "products" / "dxf" / "export"
        export_dir.mkdir(parents=True, exist_ok=True)
        target = export_dir / "plan_clean.dxf"
        _write_dxf(target, plan)
        if language is None:
            jobs.write_export_manifest(export_dir, [target], "local")
        else:
            jobs.write_export_manifest(export_dir, [target], "local", language=language, level=level_id)

    monkeypatch.setattr(jobs, "run_export", run_export)
    monkeypatch.setattr(jobs, "run_export_ifc", lambda *_a, **_k: None)
    monkeypatch.setattr(controller, "chosen_las_path", lambda _project: las)
    monkeypatch.setattr(ai_review, "check_exports_consistent", lambda *_a, **_k: {})
    return calls


def _review_step(project: Path, language: str | None, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """``run_review_step`` as the DXF job calls it (``language`` = the run's ``--lang``), with a fake review that
    applied edits, so the review exports again through the in-process export."""
    import sys
    import types
    from types import SimpleNamespace

    import samcloud.assistant as assistant_package

    monkeypatch.delenv("SAMCLOUD_AI_REVIEW_STEP", raising=False)
    result = {"status": "ok", "reason": "", "provider": "openai", "model": "m", "scope": LEVEL, "turns": 1,
              "applied_edits": 1, "rejected_edits": 0, "edit_ids": ["E1"], "applied_ops": 1, "input_tokens": 1,
              "output_tokens": 1, "seconds": 1.0, "summary": "ok"}
    fake = types.ModuleType("samcloud.assistant.review")
    fake.review_settings_active = lambda settings=None, creds=None: (True, "")
    fake.setup_hint = lambda settings, creds: None
    fake.run_review = lambda *args, **kwargs: SimpleNamespace(to_dict=lambda: dict(result))
    monkeypatch.setitem(sys.modules, "samcloud.assistant.review", fake)
    monkeypatch.setattr(assistant_package, "review", fake, raising=False)
    monkeypatch.setattr(ai_review, "resolve_settings",
                        lambda **_k: SimpleNamespace(provider="openai", model="m", review_timeout_s=0.0))
    monkeypatch.setattr(ai_review, "rescore_after_export", lambda *_a, **_k: None)
    return ai_review.run_review_step(project, LEVEL, "indoor", ai_review=True, logger=lambda _t: None,
                                     poll_seconds=0.02, language=language)


def _manifest(project: Path) -> dict[str, Any]:
    return json.loads((project / "products" / "dxf" / "export" / "last_export.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("run_language", ["de", "en"])
def test_review_export_and_final_export_write_the_same_language(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                run_language: str) -> None:
    plan = make_plan()
    calls = _fake_exports(tmp_path, plan, monkeypatch)
    monkeypatch.setattr(Q, "_current_language", lambda: "en" if run_language == "de" else "de")  # UI differs
    review = _review_step(tmp_path, run_language, monkeypatch)
    assert calls[-1]["language"] == run_language and not review["reexport"].get("error")
    after_review = _manifest(tmp_path)["language"]
    labels_after_review = Q.check_dxf_labels(ctx_of(plan, tmp_path))

    # the run's final export (run_all passes its --lang through _language_kwargs)
    jobs.run_export(tmp_path, tmp_path / "cloud.las", LEVEL, None, None, None, variant="ortho",
                    **jobs._language_kwargs(run_language))
    assert _manifest(tmp_path)["language"] == after_review == run_language
    labels_final = Q.check_dxf_labels(ctx_of(plan, tmp_path))
    assert labels_final.score == pytest.approx(labels_after_review.score) == pytest.approx(1.0)
    assert labels_final.passed and labels_after_review.passed


def test_without_a_run_language_both_exports_keep_the_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = make_plan()
    calls = _fake_exports(tmp_path, plan, monkeypatch)
    _review_step(tmp_path, None, monkeypatch)
    assert calls[-1]["language"] is None  # no --lang: the review exports like the final export without one
    ai_review.refresh_exports(tmp_path, LEVEL, "indoor", {"status": "ok", "applied_ops": 1}, rescore=False,
                              language="en")
    assert calls[-1]["language"] == "en"


def test_the_dxf_job_passes_its_language_to_the_review() -> None:
    import inspect

    source = inspect.getsource(jobs._run_all_steps)
    assert "language=language" in source[source.index("run_review_step("):source.index("review_box.clear()")]


def test_label_language_is_compared_with_the_requested_language(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = make_plan()
    export_dir = tmp_path / "products" / "dxf" / "export"
    export_dir.mkdir(parents=True)
    _write_dxf(export_dir / "plan_clean.dxf", plan)
    monkeypatch.setattr(Q, "_current_language", lambda: "en")
    manifest = {"level": LEVEL, "files": ["plan_clean.dxf"], "coordinates": "local"}
    # asked for German: German labels are right although the UI is English
    (export_dir / "last_export.json").write_text(json.dumps({**manifest, "language": "de"}), encoding="utf-8")
    check = Q.check_dxf_labels(ctx_of(plan, tmp_path))
    assert check.passed and check.metrics["requested_language"] == "de"
    # no language recorded: the pipeline texts (German) do not silently count as the English UI language
    (export_dir / "last_export.json").write_text(json.dumps(manifest), encoding="utf-8")
    check = Q.check_dxf_labels(ctx_of(plan, tmp_path))
    assert not check.passed and check.score == pytest.approx(0.6) and "asked for 'en'" in check.details
