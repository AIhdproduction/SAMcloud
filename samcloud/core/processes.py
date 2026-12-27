# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Whether a recorded process id still belongs to the job that recorded it."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import time
from typing import Any

RUN_RECORD = "running_process.json"  # in products: the last run that holds no lock of its own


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


def recorded_run(products: Path) -> dict[str, Any] | None:
    """The record of :func:`record_run` while that process lives; its id and creation time must both match, so a crash
    or a restart of the computer never leaves a run behind."""
    try:
        import psutil  # here, so that the app opens without it
    except ImportError:
        return None
    try:
        record = json.loads((Path(products) / RUN_RECORD).read_text(encoding="utf-8"))
        alive = abs(psutil.Process(int(record["pid"])).create_time() - float(record["pid_started_at"])) < 1.0
        return record if alive and float(record["started_at"]) else None
    except (OSError, KeyError, TypeError, ValueError, psutil.Error):
        return None


def record_run(products: Path, phase: str) -> None:
    """Tell the app that this process works on the project, from the workflow step ``phase`` on. Never stops the run."""
    if recorded_run(products) is not None:  # the run that was first stays visible
        return
    try:
        import psutil

        path = Path(products) / RUN_RECORD
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"pid": os.getpid(), "pid_started_at": psutil.Process().create_time(),
                                    "started_at": time.time(), "phase": phase}), encoding="utf-8")
    except (ImportError, OSError):
        pass
