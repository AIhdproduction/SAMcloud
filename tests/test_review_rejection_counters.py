# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Review counters distinguish rejected edits, failed tools and unverified photo evidence."""

import json

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import edit_evidence, rejections, review
from samcloud.assistant.providers.base import ContextError
from test_assistant_agent import FakeProvider, call
from test_assistant_review import CREDS, _settings, _use, verdict


def test_history_refusals_do_not_inflate_the_qa_gate():
    result = rejections.analyze(report={"rejected_edits": 5, "history_rejected_edits": 3})
    assert {row["category"]: row["count"] for row in result["rows"]} == {"qa_check": 2, "history": 3}
    assert result["total_rejected"] == 5


def test_tool_errors_and_unchecked_photos_are_separate_from_rejections():
    result = rejections.analyze(report={"rejected_edits": 2, "tool_errors": 5,
                                        "photo_not_checked": [{"element": "wall", "ops": ["move_wall"]}]})
    assert result["total_rejected"] == 2
    assert [(row["category"], row["count"]) for row in result["rows"]] == [("qa_check", 2)]
    assert {row["title"]: row["count"] for row in result["diagnostics"]} == {
        "tool errors": 5, "photo evidence not checked": 1}
    reasons, diagnostics = rejections.markdown_table(result).split("| Diagnostic |")
    assert "tool errors" in diagnostics and "tool errors" not in reasons


@pytest.mark.parametrize("op", ["delete_wall", "add_opening", "set_opening", "set_opening_width"])
@pytest.mark.parametrize("label", ["photo", "mixed"])
def test_unmeasured_photo_claim_defaults_to_points(op, label):
    assert edit_evidence.classify(op, declared=label) == ("points", None, "default")


def test_measured_evidence_and_other_declarations_keep_their_source():
    assert edit_evidence.classify("add_opening", {"_evidence": {"views": 3}}, "mixed") == ("mixed", 3, "tool")
    assert edit_evidence.classify("delete_wall", declared="photo", tool_views=2) == ("photo", 2, "tool")
    assert edit_evidence.classify("move_wall", declared="photo") == ("photo", None, "declared")


def test_report_persists_error_keys_and_bounded_examples_across_turns(tmp_path, monkeypatch):
    project = make_project(tmp_path, with_cloud=True)
    calls = [call("missing_tool", query=str(index) + "x" * 300) for index in range(5)]
    script = [calls[0], ContextError("maximum context length"), calls[1], verdict(),
              *calls[2:], call("missing_tool", _raw="invalid"), call("another_missing_tool", query="different"), verdict()]
    _use(monkeypatch, FakeProvider(script))
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=_settings(), creds=dict(CREDS))
    assert report.status in ("ok", "no_changes"), report.reason
    saved = json.loads(review.report_path(project, LEVEL_ID).read_text(encoding="utf-8"))[-1]
    assert saved["tool_errors"] == 7 and saved["rejected_edits"] == 0
    details = saved["tool_error_details"]
    key = "assistant.agent.unknown_tool"
    assert details["another_missing_tool"][key] == {"count": 1, "examples": ['{"query":"different"}']}
    errors = details["missing_tool"][key]
    assert errors["count"] == 5 and len(errors["examples"]) == 3
    for index, example in enumerate(errors["examples"]):
        assert len(example) <= 160 and example.startswith('{"query":"' + str(index))
    assert details["missing_tool"]["assistant.agent.bad_arguments"] == {"count": 1, "examples": ['{"_raw":"invalid"}']}
