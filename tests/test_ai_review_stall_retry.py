# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""P0.7 stall guard: the hung work is really stopped, the stalled batch is retried once at half size and the report
records what the turn was doing (phase / tool / args) plus the stall count.  Fake providers and one fake child process
only; no network, no model, no app."""

from __future__ import annotations

import asyncio
import copy
import json
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import review
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.providers import claude_code
from samcloud.assistant.providers.base import ChatMessage, ChatResponse, ToolCall, Usage
from test_assistant_agent import FakeProvider, say
from test_assistant_review import CREDS, _settings, _use, verdict


# ---------------------------------------------------------------------------------------------------- fake provider


class StallProvider(FakeProvider):
    """Scripted provider whose ``"block"`` steps hang until ``cancel()`` releases them.

    The script is consumed one entry per ``chat`` call: ``"block"`` blocks on a fresh event (the stall guard must call
    ``cancel`` to release it), any other entry is a normal reply (a :class:`ChatMessage`)."""

    def __init__(self, script: list[Any], **kwargs: Any) -> None:
        super().__init__([], **kwargs)
        self._script = list(script)
        self._block: threading.Event | None = None
        self.cancel_calls = 0
        self.ended = 0
        self.chat_calls = 0

    def cancel(self) -> None:
        self.cancel_calls += 1
        block = self._block
        if block is not None:
            block.set()

    def chat(
        self,
        messages: list[ChatMessage],
        tools: list[Any],
        *,
        model: str,
        max_tokens: int,
        timeout: float,
    ) -> ChatResponse:
        self.chat_calls += 1
        step: Any = self._script.pop(0) if self._script else say("done")
        if step == "block":
            self._block = threading.Event()
            # the guard times out after ~1 s; the event is only set by cancel(), so a regression fails, not hangs
            self._block.wait(30)
            self.ended += 1
            return ChatResponse(
                ChatMessage("assistant", "late"), Usage(*self.usage), "end_turn", model
            )
        self.requests.append(copy.deepcopy(messages))
        self.tools_seen.append([spec.name for spec in tools])
        message = copy.deepcopy(step)
        return ChatResponse(
            message,
            Usage(*self.usage),
            "tool_use" if message.tool_calls else "end_turn",
            model,
        )


def _review_settings(**overrides: Any) -> Any:
    """``_settings`` plus the review-only ``review_dossiers`` attribute (not a constructor field)."""
    dossiers = bool(overrides.pop("review_dossiers", False))
    settings = _settings(**overrides)
    settings.review_dossiers = dossiers
    return settings


def _six_ids(project: Path) -> list[str]:
    domain = IndoorDomain(project, LEVEL_ID)
    rows = review._element_rows(domain, domain.load_base())
    ids = [str(row["id"]) for row in rows[:6]]
    assert len(ids) == 6, ids
    return ids


def _run_six_object_review(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, StallProvider, list[str]]:
    """One batch of 6 objects: full batch stalls -> half 1 answers -> half 2 stalls."""
    ids = _six_ids(project)
    first = ids[:3]
    monkeypatch.setattr(
        review, "make_batches", lambda rows, size, kind: [list(rows[:6])]
    )
    provider = StallProvider(
        ["block", verdict(*[(item, "ok", "fine") for item in first]), "block"]
    )
    _use(monkeypatch, provider)
    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_review_settings(review_stall_s=1.0, review_timeout_s=0),
        creds=dict(CREDS),
        logger=lambda _line: None,
    )
    return report, provider, ids


# ---------------------------------------------------------------------------------------------- (a) cancel / thread


def test_stall_calls_cancel_and_the_worker_thread_ends() -> None:
    class Blocking:
        def __init__(self) -> None:
            self.gate = threading.Event()
            self.cancel_called = False
            self.ended = False

        def cancel(self) -> None:
            self.cancel_called = True
            self.gate.set()

        def work(self) -> str:
            assert self.gate.wait(30)
            self.ended = True
            return "late"

    blocking = Blocking()
    heartbeat: dict[str, Any] = {"t": time.monotonic()}
    before = {thread.ident for thread in threading.enumerate()}
    started = time.monotonic()
    finished, value = review._run_watched(
        blocking.work, heartbeat, 0.5, float("inf"), cancel=blocking.cancel
    )

    assert finished is False and value is None
    assert blocking.cancel_called is True and blocking.ended is True
    assert heartbeat["stall_detected"] is True and heartbeat["stalled_for"] >= 0.5
    assert time.monotonic() - started < 5.0
    assert not [
        thread
        for thread in threading.enumerate()
        if thread.name == "ai-review-turn"
        and thread.ident not in before
        and thread.is_alive()
    ]


# ------------------------------------------------------------------------------------ (b) child process termination


def test_terminate_process_tree_kills_a_fake_child_process() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    try:
        assert child.poll() is None
        claude_code.terminate_process_tree(child.pid)
        child.wait(timeout=10)
        assert child.poll() is not None
    finally:
        if (
            child.poll() is None
        ):  # never leave a process behind, whatever the assertion outcome
            child.kill()
            child.wait(timeout=5)


def test_claude_cancel_stops_the_task_and_the_started_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    connected = threading.Event()

    class FakeClient:
        def __init__(self, options: Any) -> None:
            self.options = options
            self._transport: Any = None

        async def __aenter__(self) -> "FakeClient":
            self._transport = types.SimpleNamespace(
                _process=types.SimpleNamespace(pid=child.pid)
            )
            connected.set()
            return self

        async def __aexit__(self, *_exc: Any) -> bool:
            return False

        async def query(self, _prompt: str) -> None:
            await asyncio.sleep(600)

        async def receive_response(self):
            if False:  # pragma: no cover - query blocks first; this keeps the method an async generator
                yield None

    class Options:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    sdk = types.SimpleNamespace(ClaudeAgentOptions=Options, ClaudeSDKClient=FakeClient)
    monkeypatch.setattr(
        claude_code.ClaudeCodeProvider, "_sdk", staticmethod(lambda: sdk)
    )
    provider = claude_code.ClaudeCodeProvider(oauth_token="")
    errors: list[BaseException] = []

    def run() -> None:
        try:
            provider.run_agent(
                "system", "question", [], None, model="claude-sonnet-5-5", timeout=60
            )
        except BaseException as error:  # noqa: BLE001 - the fake session ends with a mapped ProviderError
            errors.append(error)

    thread = threading.Thread(target=run, name="claude-test-run")
    thread.start()
    try:
        assert connected.wait(10)
        deadline = time.monotonic() + 10
        while (
            provider._client is None and time.monotonic() < deadline
        ):  # the CLI pid is exposed through the client
            time.sleep(0.01)
        assert provider._client is not None
        provider.cancel()
        thread.join(15)
        assert not thread.is_alive()
        child.wait(timeout=10)
        assert child.poll() is not None
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


# ----------------------------------------------------------------------------------- (c) 6 objects -> 3 + 3 retry


def test_a_stalled_batch_is_retried_as_two_halves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=False)
    report, provider, ids = _run_six_object_review(project, monkeypatch)
    first, second = ids[:3], ids[3:]

    assert [stall["batch"] for stall in report.stalls][:2] == ["1", "1.2"], (
        report.stalls
    )
    assert report.stall_count == len(report.stalls) == 2
    assert "batch 1 stalled" in report.notes and "batch 1.2 stalled" in report.notes
    assert (
        provider.cancel_calls == 2 and provider.ended == 2
    )  # the full batch and half 2 were really stopped

    checked = {entry["id"] for entry in report.elements if entry["action"] == "checked"}
    assert set(first) <= checked  # the successful half is checked
    assert not (set(second) & checked)  # the half that stalled again stays unchecked
    assert report.elements_checked == 3


# ----------------------------------------------------------------------------- (d) report stalls with phase / tool


def test_report_records_the_stall_phase_and_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=False)
    report, _provider, _ids = _run_six_object_review(project, monkeypatch)

    assert report.stalls and report.stall_count == len(report.stalls)
    for stall in report.stalls:
        assert set(stall) == {"batch", "phase", "tool", "args_summary", "seconds"}
        assert (
            stall["phase"] == "model"
        )  # the fake blocks while waiting for the model's answer
        assert stall["tool"] == "" and stall["seconds"] > 0

    runs = json.loads(review.report_path(project, LEVEL_ID).read_text(encoding="utf-8"))
    assert runs[-1]["stalls"] == report.stalls
    assert runs[-1]["stall_count"] == report.stall_count


def test_heartbeat_records_the_tool_phase_and_its_arguments() -> None:
    heartbeat: dict[str, Any] = {
        "t": time.monotonic(),
        "phase": "model",
        "tool": "",
        "args_summary": "",
    }
    wrapper = review._DeadlineProvider(object(), float("inf"), heartbeat)
    call = ToolCall("t1", "element_fit", {"element_id": "W001"})

    wrapper.tool_started(call)
    assert heartbeat["phase"] == "tool:element_fit"
    assert heartbeat["tool"] == "element_fit" and "W001" in heartbeat["args_summary"]

    wrapper.tool_finished(call)
    assert (
        heartbeat["phase"] == "model"
        and heartbeat["tool"] == ""
        and heartbeat["args_summary"] == ""
    )


def test_deadline_provider_cancel_without_an_inner_hook_is_a_no_op() -> None:
    wrapper = review._DeadlineProvider(object(), float("inf"), {"t": time.monotonic()})
    wrapper.cancel()  # must not raise, must still abandon the turn
    assert wrapper.abandoned is True


# ---------------------------------------------------------------------------------- (e) no retry when time is short


def test_no_retry_when_too_little_time_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path, with_cloud=False)
    _six_ids(project)
    monkeypatch.setattr(
        review, "make_batches", lambda rows, size, kind: [list(rows[:6])]
    )
    monkeypatch.setattr(review, "MIN_REVIEW_TIMEOUT_S", 1.0)
    monkeypatch.setattr(review, "MIN_TURN_S", 0.5)
    monkeypatch.setattr(review, "THREAD_GRACE_S", 0.1)
    provider = StallProvider(["block"])
    _use(monkeypatch, provider)

    report = review.run_review(
        project,
        LEVEL_ID,
        kind="indoor",
        settings=_review_settings(review_stall_s=1.0, review_timeout_s=1.6),
        creds=dict(CREDS),
        logger=lambda _line: None,
    )

    assert provider.chat_calls == 1  # no half retry was started
    assert report.batches == 1
    assert len(report.stalls) == 1 and report.stalls[0]["batch"] == "1"
    assert report.elements_checked == 0


# -------------------------------------------------------------------------------------------------------- sanity


def test_run_watched_returns_the_value_of_a_fast_turn() -> None:
    heartbeat: dict[str, Any] = {"t": time.monotonic()}
    finished, value = review._run_watched(lambda: 42, heartbeat, 1.0)
    assert finished is True and value == 42
    assert "stall_detected" not in heartbeat and "deadline_hit" not in heartbeat
