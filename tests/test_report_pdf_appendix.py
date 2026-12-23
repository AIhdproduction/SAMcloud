# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Appendix of the protocol: no empty section without log warnings, camera-list hint, CLI flag."""

from __future__ import annotations

from pathlib import Path

from samcloud.report.__main__ import main as cli_main
from samcloud.report.collect import Section
from samcloud.report.generate import list_protocols
from samcloud.report.pdf import _Ctx, sec_appendix
from test_report_collect import make_project
from test_report_pdf_round2 import texts


def make_ctx(language: str, camera_list: bool) -> _Ctx:
    return _Ctx(type("D", (), {"sections": {}, "project": {}})(), language, {"camera_list": camera_list}, None)


def test_appendix_without_warnings_says_so_and_hints_at_camera_list() -> None:
    section = Section("appendix", "ok", "derived", {"cameras_per_image": [{"name": "a.jpg", "camera_id": 1}], "warnings": []}, [])
    de = texts(sec_appendix(make_ctx("de", False), section))
    assert "Keine Warnungen im Lauf-Log gefunden." in de and "Kamera-Liste pro Bild" in de and "--camera-list" in de
    en = texts(sec_appendix(make_ctx("en", False), section))
    assert "No warnings found in the run log." in en and "--camera-list" in en
    enabled = texts(sec_appendix(make_ctx("en", True), section))
    assert "No warnings found" in enabled and "switched off" not in enabled


def test_appendix_with_warnings_lists_them_without_the_empty_line() -> None:
    section = Section("appendix", "ok", "derived", {"cameras_per_image": [], "warnings": ["WARNING: something"]}, [])
    text = texts(sec_appendix(make_ctx("en", False), section))
    assert "WARNING: something" in text and "No warnings found" not in text


def test_cli_camera_list_flag_and_no_camera_list(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    assert cli_main([str(project), "--lang", "en", "--camera-list"]) == 0
    assert cli_main([str(project), "--lang", "en", "--no-camera-list"]) == 0
    assert len(list_protocols(project)) == 2


def test_protocol_contains_resolved_review_model(tmp_path: Path) -> None:
    from samcloud.assistant.review import ReviewReport, _write_report
    from samcloud.report.collect import collect_protocol_data

    project = make_project(tmp_path)
    _write_report(project, ReviewReport(status="ok", scope="site", provider="anthropic", model="claude-opus-6"))
    section = collect_protocol_data(project).sections["appendix"]
    assert section.data["ai_reviews"] == [{"scope": "site", "provider": "anthropic", "model": "claude-opus-6"}]
    for language in ("de", "en"):
        text = texts(sec_appendix(make_ctx(language, False), section))
        assert "claude-opus-6" in text and "auto-opus" not in text


def test_protocol_contains_resolved_advisor_model_without_review(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from samcloud.assistant.advisor import Advisor
    from samcloud.report.collect import collect_protocol_data

    project = make_project(tmp_path)
    advisor = Advisor(project, "site", None, SimpleNamespace(name="anthropic"), model="claude-opus-6")
    advisor.write_report()
    section = collect_protocol_data(project).sections["appendix"]
    assert section.data["ai_reviews"] == [{"scope": "site", "provider": "anthropic", "model": "claude-opus-6"}]
    for language in ("de", "en"):
        text = texts(sec_appendix(make_ctx(language, False), section))
        assert "claude-opus-6" in text and "auto-opus" not in text
