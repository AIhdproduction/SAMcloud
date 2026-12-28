# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A clock for guards that ask "has nothing happened for too long?": it stands still while the computer sleeps.

``time.monotonic()`` runs on during sleep, so the first look after waking up would take the whole night for silence.  A
thread reads the clock every :data:`TICK_S`; a gap of more than :data:`GAP_S` between two readings means that this
process did not run at all, and the gap does not count.  Whoever reads first after waking up finds the gap, so it does not
matter which thread that is.  Work or silence of a running process always counts.
"""

from __future__ import annotations

import threading
import time

TICK_S = 5.0
GAP_S = 30.0

_LOCK = threading.Lock()
_last: float | None = None
_skipped = 0.0


def _look() -> float:
    """Take the present reading into account; seconds that do not count so far."""
    global _last, _skipped
    with _LOCK:
        now = time.monotonic()
        if _last is None:
            threading.Thread(target=_tick, name="awake-clock", daemon=True).start()
        elif now - _last > GAP_S:  # a clock that is set back is no sleep: nothing is ever taken away again
            _skipped += now - _last
        _last = now
        return _skipped


def _tick() -> None:
    pause = threading.Event()
    while not pause.wait(TICK_S):
        _look()


def clock(reading: float | None = None) -> float:
    """``time.monotonic()`` (or ``reading`` of it) without the time in which the computer slept."""
    skipped = _look()
    return (time.monotonic() if reading is None else reading) - skipped


__all__ = ["GAP_S", "TICK_S", "clock"]
