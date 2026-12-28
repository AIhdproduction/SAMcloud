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


def process_started(pid: int) -> float | None:
    """Creation time for a persisted job identity, when the operating system provides it."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        import psutil
    except ImportError:
        return None
    try:
        return psutil.Process(pid).create_time()
    except (psutil.Error, ValueError, TypeError):
        return None


def pid_reused(pid: int, started: str | None, birth: float | None = None) -> bool:
    """True when the process ``pid`` was created after the job said it ``started`` (ISO time): the job ended without
    recording it (crash, restart of the computer) and the system gave its id to another program."""
    created = process_started(pid)
    if created is None:
        return False
    try:
        if birth is not None:
            return created != float(birth)
        return created > datetime.fromisoformat(str(started)).timestamp() + 60
    except (ValueError, TypeError):
        return False


def kill_tree(process: Any) -> set[int]:
    """Freeze each parent before listing its children, then kill parents first using PID-checked handles."""
    import psutil

    family = []
    pending = [process]
    try:
        for member in pending:
            try:
                member.suspend()
                family.append(member)
                pending.extend(member.children())
            except psutil.NoSuchProcess:
                continue
        for member in family:
            try:
                member.kill()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(family, timeout=10)
        if alive:
            raise TimeoutError("A worker did not stop in time.")
        return {member.pid for member in family}
    finally:
        for member in family:
            try:
                if member.is_running():
                    member.resume()
            except psutil.Error:
                pass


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


IN_PROJECT = "<project>/"  # how the note writes a path of the project, so that it also fits a copy


def _paths(value: Any, change: Any) -> Any:
    if isinstance(value, dict):
        return {key: _paths(item, change) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_paths(item, change) for item in value]
    return change(str(value)) if isinstance(value, (str, Path)) else value


def _write_note(products: Path, note: dict[str, Any]) -> None:
    path = Path(products) / FINISHED_CLOUD
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(note, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(temporary, path)
    except (OSError, TypeError, ValueError) as error:
        print(f"WARNING: The finished cloud could not be noted; a stopped run would classify again: {error}", flush=True)


def note_finished_cloud(products: Path, note: dict[str, Any]) -> None:
    """From here on a stopped run continues with the splat and the exports. ``note["cloud"]`` is relative to ``products``."""
    project = Path(products).resolve().parent

    def relative(text: str) -> str:
        path = Path(text)
        return IN_PROJECT + path.relative_to(project).as_posix() if path.is_absolute() and path.is_relative_to(project) else text

    _write_note(products, _paths(note, relative))


def finished_cloud(products: Path) -> dict[str, Any] | None:
    """The note of a run that stopped after its cloud was finished, while that cloud is whole and fits the cameras.

    The paths in it are absolute again. ``dense_dir`` and ``export_classes`` are None when they do not lie in this project."""
    from samcloud.core.complete_file import complete

    products = Path(products).resolve()
    project = products.parent
    try:
        note = json.loads((products / FINISHED_CLOUD).read_text(encoding="utf-8"))
        cloud = (products / note["cloud"]).resolve()
    except (OSError, KeyError, TypeError, ValueError):
        return None
    if not cloud.is_relative_to(products) or not complete(cloud) or is_outdated(products, "classified") or is_outdated(products, "dense"):
        return None
    note = _paths(note, lambda text: str(project / text[len(IN_PROJECT):]) if text.startswith(IN_PROJECT) else text)
    for name in ("dense_dir", "export_classes"):
        path = Path(note.get(name) or project.parent).resolve()
        note[name] = str(path) if path.is_relative_to(project) and path.exists() else None
    return note


def supersede_finished_cloud(products: Path, superseded: bool = True) -> None:
    """Another run starts: until it changes the cloud the note stays, but the state of the project is the one of that run."""
    path = Path(products) / FINISHED_CLOUD
    try:
        note = json.loads(path.read_text(encoding="utf-8"))
        if bool(note.get("superseded")) != superseded:
            _write_note(products, {**note, "superseded": superseded})
    except (OSError, AttributeError, ValueError):
        pass


def forget_finished_cloud(products: Path) -> None:
    """The run is over, or another one starts to change the cloud."""
    (Path(products) / FINISHED_CLOUD).unlink(missing_ok=True)
