# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The inner stall guard forwards liveness of a working turn to the outer hang guard (``on_alive``), but never for a
hung turn (heartbeat not advancing)."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from samcloud.assistant import review


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review, "POLL_S", 0.01)
    monkeypatch.setattr(review, "ALIVE_FORWARD_S", 0.05)
    monkeypatch.setattr(review, "CANCEL_WAIT_S", 0.2)


def _beating(heartbeat: dict[str, Any], seconds: float):
    def run() -> str:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            heartbeat["t"] = time.monotonic()
            time.sleep(0.005)
        return "done"

    return run


def test_on_alive_called_while_heartbeat_advances() -> None:
    heartbeat: dict[str, Any] = {}
    calls: list[float] = []
    finished, value = review._run_watched(
        _beating(heartbeat, 0.4), heartbeat, 5.0, on_alive=lambda beat: calls.append(beat["t"])
    )
    assert (finished, value) == (True, "done")
    assert len(calls) >= 2
    assert calls == sorted(calls) and len(set(calls)) == len(calls)


def test_on_alive_never_called_for_a_hung_turn_and_stall_guard_trips() -> None:
    heartbeat: dict[str, Any] = {}
    calls: list[Any] = []
    release = threading.Event()
    finished, value = review._run_watched(
        lambda: release.wait(5.0), heartbeat, 0.15, on_alive=calls.append
    )
    release.set()
    assert (finished, value) == (False, None)
    assert heartbeat.get("stall_detected") is True
    assert calls == []


def test_on_alive_exception_does_not_break_the_loop() -> None:
    heartbeat: dict[str, Any] = {}
    calls: list[int] = []

    def boom(beat: dict[str, Any]) -> None:
        calls.append(1)
        raise RuntimeError("abandoned")

    finished, value = review._run_watched(_beating(heartbeat, 0.4), heartbeat, 5.0, on_alive=boom)
    assert (finished, value) == (True, "done")
    assert len(calls) >= 2


def test_default_on_alive_none_behaves_as_before() -> None:
    heartbeat: dict[str, Any] = {}
    assert review._run_watched(_beating(heartbeat, 0.15), heartbeat, 5.0) == (True, "done")
    with pytest.raises(ValueError):
        review._run_watched(lambda: (_ for _ in ()).throw(ValueError("x")), {}, 5.0)
