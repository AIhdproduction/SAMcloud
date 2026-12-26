# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The review takes the elements of the shell check first and runs unchanged when the check is missing."""

from __future__ import annotations

import sys
from types import ModuleType
from typing import Any

import pytest

from assistant_synthetic import make_plan
from samcloud.assistant import shell_findings
from samcloud.assistant.prompts_indoor import batch_prompt, final_prompt
from samcloud.assistant.review_priority import Priority

FOUND = [{"kind": "open_edge", "element": "", "storey": "EG", "at": [0.1, 2.0], "size": 1.4},
         {"kind": "wall_in_stair", "element": "W005", "stair": "S001", "storey": "EG", "at": [4.0, 1.0], "size": 0.3},
         {"kind": "ceiling_hole", "element": "", "storey": "EG", "at": [6.0, 2.0], "size": 2.0},
         {"kind": "something_new", "element": "W001", "at": [0, 0], "size": 1}]


def _check(monkeypatch: pytest.MonkeyPatch, report: Any) -> None:
    module = ModuleType("samcloud.bim.shell_check")
    module.shell_report = lambda scene, geometry: report  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "samcloud.bim.shell_check", module)


def test_findings_name_their_plan_elements(monkeypatch: pytest.MonkeyPatch) -> None:
    _check(monkeypatch, {"findings": FOUND})
    rows = shell_findings.measure(make_plan())
    assert [row["kind"] for row in rows] == ["wall_in_stair", "ceiling_hole", "open_edge"]
    assert rows[0]["ids"] == ["W005"] and rows[1]["ids"] == ["R002"] and set(rows[2]["ids"]) == {"R001", "W004"}


@pytest.mark.parametrize("report", [{"error": "x", "findings": []}, {}, {"findings": None}, {"findings": ["?"]}])
def test_no_findings_when_the_check_failed(monkeypatch: pytest.MonkeyPatch, report: dict[str, Any]) -> None:
    _check(monkeypatch, report)
    assert shell_findings.measure(make_plan()) == []


def test_no_findings_when_the_check_does_not_exist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "samcloud.bim.shell_check", None)
    assert shell_findings.measure(make_plan()) == []


def test_flagged_elements_come_first_inside_their_type_and_must_be_reviewed(monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.review import make_batches

    _check(monkeypatch, {"findings": FOUND})
    texts = shell_findings.by_element(shell_findings.measure(make_plan()))
    rows = [{"id": f"W{n:03d}", "type": "wall", "center": [n, 0]} for n in range(1, 10)] + [{"id": "R002", "type": "room", "center": [0, 0]}]
    priority = Priority.build(None, None, rows, "indoor", [], shell=texts)
    batches = priority.order(rows, 2, make_batches, "indoor")
    plain = Priority.build(None, None, rows, "indoor", []).order(rows, 2, make_batches, "indoor")
    assert {"W004", "W005"} & {row["id"] for row in batches[0]} and batches[-1][0]["id"] == plain[-1][0]["id"]
    assert plain == make_batches(rows, 2, "indoor")
    assert priority.must_review("W005") and not priority.must_review("W002")
    assert "solve it first" in batch_prompt([{"id": "W005", "type": "wall", "shell": texts["W005"]}], index=1, total=1)
    assert "fix these first" in final_prompt({}, context={"shell": shell_findings.measure(make_plan())})
