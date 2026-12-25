# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``splat_meta.json`` and ``splat_status.json``: what the pipeline tells the app, the viewer and the shares."""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from samcloud.splat.settings import QUALITIES

SCHEMA = 1
STATES = ("running", "done", "failed", "cancelled")


def splat_directory(project_dir: Path | str) -> Path:
    return Path(project_dir) / "products" / "splat"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, data: Any) -> None:
    """Atomic: a reader sees the old or the new file, never a part."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:  # Windows: a reader has the old file open right now
            if attempt == 19:
                raise
            time.sleep(0.05)


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _vector(value: Any) -> bool:
    return (isinstance(value, list) and len(value) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value))


def valid_meta(meta: Any, folder: Path) -> bool:
    """Schema, at least one start view, and every file exists inside ``folder``."""
    try:
        if meta["schema"] != SCHEMA or meta["quality"] not in QUALITIES or not meta["files"]:
            return False
        if meta["default_file"] not in meta["files"] or not meta["start_views"]:
            return False
        root = folder.resolve()
        for key, entry in meta["files"].items():
            path = Path(entry["path"])
            if key not in QUALITIES or path.is_absolute() or not (root / path).resolve().is_relative_to(root):
                return False
            if not (root / path).is_file():
                return False
        return (all(_vector(view["position"]) and _vector(view["look_at"]) for view in meta["start_views"])
                and _vector(meta["bounds"]["min"]) and _vector(meta["bounds"]["max"]))
    except (KeyError, TypeError, AttributeError, OSError, ValueError):
        return False


def load_splat_meta(project_dir: Path | str) -> dict[str, Any] | None:
    folder = splat_directory(project_dir)
    meta = read_json(folder / "splat_meta.json")
    return meta if meta is not None and valid_meta(meta, folder) else None


def run_process(status: dict[str, Any] | None) -> Any | None:
    """The psutil process that wrote a ``running`` status; pid and creation time must both match (pids are reused)."""
    try:
        import psutil  # here, so that the app opens without it
    except ImportError:
        return None
    try:
        if status["state"] != "running":
            return None
        process = psutil.Process(int(status["pid"]))
        return process if abs(process.create_time() - float(status["pid_started_at"])) < 1.0 else None
    except (KeyError, TypeError, ValueError, psutil.Error):
        return None


def write_status(project_dir: Path | str, state: str, step: str = "", progress: float = 0.0, *, started_at: str,
                 message_key: str = "", error: str = "") -> None:
    """Status of the calling process; ``pid_started_at`` is its creation time in seconds since 1970."""
    import psutil

    process = psutil.Process()
    write_json(splat_directory(project_dir) / "splat_status.json", {
        "state": state, "step": step, "progress": round(min(1.0, max(0.0, progress)), 4), "message_key": message_key,
        "error": error, "started_at": started_at, "updated_at": now(), "pid": process.pid,
        "pid_started_at": process.create_time()})


def ended(project_dir: Path | str, status: dict[str, Any], state: str, message_key: str, error: str = "") -> dict[str, Any]:
    """Status after an attempt without a result. A valid earlier result stays what counts: the state is then ``done``
    and ``last_attempt`` tells what went wrong; otherwise the state is ``failed`` or ``cancelled`` itself."""
    attempt = {"state": state, "message_key": message_key, "error": error}
    if load_splat_meta(project_dir) is None:
        return {**status, **attempt}
    return {**status, "state": "done", "step": "publish", "progress": 1.0, "message_key": "splat.status.done", "error": "",
            "last_attempt": {**attempt, "step": status.get("step", ""), "ended_at": now()}}


def load_splat_status(project_dir: Path | str) -> dict[str, Any] | None:
    """The status; a ``running`` one whose process is gone has ended without a result."""
    status = read_json(splat_directory(project_dir) / "splat_status.json")
    if status is None or status.get("state") not in STATES:
        return None
    if status["state"] == "running" and run_process(status) is None:
        status = ended(project_dir, status, "failed", "splat.error.interrupted")
    return status


def cancel_run(project_dir: Path | str) -> bool:
    """Stop the running splat process of this project and its children, nothing else; False when none runs."""
    path = splat_directory(project_dir) / "splat_status.json"
    status = read_json(path)
    process = run_process(status)
    if process is None:
        return False
    import psutil

    try:
        family = [process, *process.children(recursive=True)]  # the runner first: it must not start another child
    except psutil.Error:
        family = [process]
    for member in family:
        try:
            member.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(family, timeout=10)
    write_json(path, {**ended(project_dir, status, "cancelled", "splat.status.cancelled"), "updated_at": now()})
    return True
