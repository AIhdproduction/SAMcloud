# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Whether a recorded process id still belongs to the job that recorded it."""

from __future__ import annotations

from datetime import datetime


def pid_reused(pid: int, started: str | None) -> bool:
    """True when the process ``pid`` was created after the job said it ``started`` (ISO time): the job ended without
    recording it (crash, restart of the computer) and the system gave its id to another program."""
    try:
        import psutil  # here, so that the app opens without it
    except ImportError:
        return False
    try:
        return psutil.Process(pid).create_time() > datetime.fromisoformat(str(started)).timestamp() + 60
    except (ValueError, psutil.Error):
        return False
