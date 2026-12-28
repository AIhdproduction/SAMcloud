# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``splat_meta.json`` and ``splat_status.json``: what the pipeline tells the app, the viewer and the shares."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from samcloud.core.configuration import load_yaml
from samcloud.core.project_manager import PROJECT_FILENAME
from samcloud.splat.settings import QUALITIES, chosen_trainer, read_splat_settings
from samcloud.splat.source import SplatError, dense_model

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


@functools.lru_cache(maxsize=64)
def _digest(path: str, modified: int, size: int) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def current_source(project_dir: Path | str) -> list[Any]:
    """Which dense reconstruction the project has now: its photos and their poses. Read once per version of the file."""
    path = dense_model(Path(project_dir)) / "images.bin"
    state = path.stat()
    return [4, _digest(str(path.resolve()), state.st_mtime_ns, state.st_size)]


def _outdated(project_dir: Path | str, meta: dict[str, Any]) -> bool:
    """True when the splat was made from another dense reconstruction than the project has now, or when a run found that
    photos were replaced (comparing them here would read thousands of files whenever a page asks)."""
    if meta.get("photos_changed"):
        return True
    try:
        if "source" in meta:
            return meta["source"] != current_source(project_dir)
        changed = (dense_model(Path(project_dir)) / "images.bin").stat().st_mtime
        return changed > datetime.fromisoformat(meta["created_at"]).timestamp()
    except (SplatError, OSError):  # the cameras were removed to save space: what the last run noted
        return bool(meta.get("outdated")) and meta.get("outdated_reason") != "trainer"
    except (KeyError, TypeError, ValueError):
        return True


def trainer_of(meta: dict[str, Any]) -> str:
    """Key of the trainer a splat was made with; only PERF-GS existed before the choice."""
    return "gsplat" if (meta.get("trainer") or {}).get("name") == "gsplat" else "perf_gs"


def _other_trainer(project_dir: Path | str, meta: dict[str, Any]) -> bool:
    """True when somebody picked another trainer in the settings than the one the splat was made with."""
    try:
        chosen = chosen_trainer(load_yaml(Path(project_dir) / PROJECT_FILENAME))
    except Exception:  # noqa: BLE001 - an unreadable project file says nothing about the splat
        return False
    return chosen is not None and chosen != trainer_of(meta)


def made_with_another_trainer(project_dir: Path | str) -> bool:
    """True for a splat that still fits the cloud but not the trainer in use: only the user replaces it, no automatic run."""
    made = load_splat_meta(project_dir)
    return made is not None and made["outdated_reason"] != "source" and trainer_of(made) != read_splat_settings(project_dir)["trainer"]


def load_splat_meta(project_dir: Path | str) -> dict[str, Any] | None:
    """The meta data of a complete splat, else None. ``outdated`` (always set) is True when the project got another dense
    reconstruction since: such a splat has other coordinates and must not be offered as the current one. It is also True when
    another trainer was picked since; ``outdated_reason`` is then ``trainer`` instead of ``source`` and the coordinates still fit."""
    folder = splat_directory(project_dir)
    meta = read_json(folder / "splat_meta.json")
    if meta is None or not valid_meta(meta, folder):
        return None
    reason = "source" if _outdated(project_dir, meta) else "trainer" if _other_trainer(project_dir, meta) else ""
    return {**meta, "outdated": bool(reason), "outdated_reason": reason}


def stays(project_dir: Path | str, quality: str) -> bool:
    """Whether a run on the same dense cloud keeps the splat (``--keep-current``), as far as its meta data tell."""
    shown = load_splat_meta(project_dir)
    return shown is not None and not shown["outdated_reason"] and quality in shown["files"]


def note_outdated(project_dir: Path | str) -> None:
    """Keep the answer in the file: storage compaction can remove the cameras it is found with."""
    meta = load_splat_meta(project_dir)
    if meta is not None and meta["outdated_reason"] == "source":
        write_json(splat_directory(project_dir) / "splat_meta.json", meta)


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
    """Status after an attempt without a result. A valid result of the same photos stays what counts: the state is then ``done``
    and ``last_attempt`` tells what went wrong; otherwise the state is ``failed`` or ``cancelled`` itself."""
    attempt = {"state": state, "message_key": message_key, "error": error}
    meta = load_splat_meta(project_dir)
    if meta is None or meta["outdated"]:
        return {**status, **attempt}
    return {**status, "state": "done", "step": "publish", "progress": 1.0, "message_key": "splat.status.done", "error": "",
            "last_attempt": {**attempt, "step": status.get("step", ""), "ended_at": now()}}


def load_splat_status(project_dir: Path | str) -> dict[str, Any] | None:
    """The status with ``outdated`` of :func:`load_splat_meta`; a ``running`` one whose process is gone has ended
    without a result. A complete, current splat without a status file is ``done``; None: there was no run."""
    status, meta = read_json(splat_directory(project_dir) / "splat_status.json"), load_splat_meta(project_dir)
    outdated = meta is not None and meta["outdated"]
    if status is None or status.get("state") not in STATES:
        if meta is None or outdated:
            return None
        made = str(meta.get("created_at", ""))
        status = {"state": "done", "step": "publish", "progress": 1.0, "message_key": "splat.status.done", "error": "",
                  "started_at": made, "updated_at": made}
    if status["state"] == "running" and run_process(status) is None:
        status = ended(project_dir, status, "failed", "splat.error.interrupted")
    return {**status, "outdated": outdated}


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
