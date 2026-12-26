# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Stands in for the ``time`` module of a module under test: ``monotonic()`` only moves when the test moves it, so a
cold import or a loaded machine cannot use up a time budget.  Everything else is the real ``time``."""

from __future__ import annotations

import time
from typing import Any


class FakeClock:
    def __init__(self) -> None:
        self.now = time.monotonic()  # real code that is not patched sees deadlines that lie ahead

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)
