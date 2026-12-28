# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Whether a recorded process id still belongs to the job that recorded it, and what a stopped run has finished."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import time
from typing import Any

from samcloud.core.outdated import is_outdated

RUN_RECORD = "running_process.json"  # in products: the last run that holds no lock of its own
FINISHED_CLOUD = "finished_cloud.json"  # in products: the classified and filtered cloud is ready, the run is not over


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


def record_run(products: Path, phase: str, pid: int | None = None) -> None:
    """Tell the app that this process (or ``pid``) works on the project, from the workflow step ``phase`` on. Never stops the run."""
    if recorded_run(products) is not None:  # the run that was first stays visible
        return
    try:
        import psutil

        path = Path(products) / RUN_RECORD
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"pid": pid or os.getpid(), "pid_started_at": psutil.Process(pid).create_time(),
                                    "started_at": time.time(), "phase": phase}), encoding="utf-8")
    except (ImportError, OSError, TypeError):
        pass
    except psutil.Error:  # it has ended already
        pass


def note_finished_cloud(products: Path, note: dict[str, Any]) -> None:
    """From here on a stopped run continues with the splat and the exports. ``note["cloud"]`` is relative to ``products``."""
    path = Path(products) / FINISHED_CLOUD
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(note, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(temporary, path)
    except (OSError, TypeError, ValueError) as error:
        print(f"WARNING: The finished cloud could not be noted; a stopped run would classify again: {error}", flush=True)


def finished_cloud(products: Path) -> dict[str, Any] | None:
    """The note of a run that stopped after its cloud was finished, while that cloud is there and fits the cameras."""
    products = Path(products)
    try:
        note = json.loads((products / FINISHED_CLOUD).read_text(encoding="utf-8"))
        usable = (products / note["cloud"]).stat().st_size > 0
    except (OSError, KeyError, TypeError, ValueError):
        return None
    return note if usable and not is_outdated(products, "classified") and not is_outdated(products, "dense") else None


def forget_finished_cloud(products: Path) -> None:
    """The run is over, or another one starts to change the cloud."""
    (Path(products) / FINISHED_CLOUD).unlink(missing_ok=True)
