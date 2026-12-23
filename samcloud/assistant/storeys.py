# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Storeys that were deleted or detected again: what the user asked the assistant for on one storey (edits, requests, chat)
must never act on another one that gets its id.  Nothing is thrown away: the files of such a storey are kept in
``products/assistant/deleted/<id>_<time>``."""

from __future__ import annotations

import logging
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from samcloud.app.i18n import t
from samcloud.assistant.history import _THREAD_LOCK, History, HistoryError
from samcloud.assistant.paths import assistant_dir
from samcloud.dxf.jobs import LEVEL_RENUMBERED_M, replace_with_retry
from samcloud.dxf.state import DxfProjectState, load_state, save_state

LOGGER = logging.getLogger(__name__)


def changed_storeys(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> dict[str, str]:
    """{id: name} of the storeys of ``before`` whose id is gone or names another floor in ``after``."""
    floors = {str(level["id"]): float(level["floor_z"]) for level in after}
    return {str(level["id"]): str(level.get("name") or level["id"]) for level in before
            if abs(floors.get(str(level["id"]), float("inf")) - float(level["floor_z"])) > LEVEL_RENUMBERED_M}


def save_storeys(project: Path | str, state: DxfProjectState, before: list[dict[str, Any]]) -> dict[str, str]:
    """Store ``state``, whose storeys replace ``before``, and put the assistant files of the changed ones aside; returns
    {id: name} of those.  The one way to delete storeys or to replace them by a new detection.

    Raises :class:`HistoryError` (nothing is changed) while the assistant works on one of them.  Safe order: the automatic plan
    is written back (interrupted here, the edits are applied again), the state names the folders to move
    (interrupted here, nobody writes into them and :func:`finish_storeys` moves them), the folders are moved."""
    from samcloud.assistant.service import _PENDING, _key, _level_lock

    changed = changed_storeys(before, state.levels)
    if before:  # files under an id that was not stored are left from a storey deleted by an older version
        known = {str(level["id"]) for level in before}
        changed |= {str(level["id"]): str(level.get("name") or level["id"]) for level in state.levels if str(level["id"]) not in known}
    changed = {level: name for level, name in changed.items() if assistant_dir(project, level).is_dir()}
    with ExitStack() as locks:
        for level in changed:
            lock = _level_lock(_key(Path(project), level))
            if not lock.acquire(blocking=False):
                raise HistoryError(t("assistant.agent.busy"), key="assistant.agent.busy")
            locks.callback(lock.release)
        with _THREAD_LOCK:  # no writer of this process is in there
            waiting = [level for level in changed if level not in state.levels_aside]
            for level in waiting:
                try:
                    History(project, level).give_back_base()
                except Exception as error:  # noqa: BLE001 - a broken file must not keep the storey for ever; all files are kept
                    if getattr(error, "key", "") == "assistant.history.locked":
                        raise
                    LOGGER.warning("assistant: automatic plan of %s not restored", level, exc_info=True)
            state.levels_aside = [*state.levels_aside, *waiting]
            save_state(project, state)
            finish_storeys(project, state)
        for level in changed:
            _PENDING.pop(_key(Path(project), level), None)
    return changed


def finish_storeys(project: Path | str, state: DxfProjectState | None = None) -> None:
    """Move the folders named in ``state.levels_aside``; one that is in use stays named (nobody writes into it) and is
    tried again at the next start."""
    state = load_state(project) if state is None else state
    if not state.levels_aside:
        return
    left = []
    with _THREAD_LOCK:
        for level in state.levels_aside:
            folder = assistant_dir(project, level)
            target = folder.parent / "deleted" / f"{level}_{time.time_ns()}"
            try:
                if folder.is_dir():
                    target.parent.mkdir(exist_ok=True)
                    replace_with_retry(folder, target)
            except OSError:
                if folder.is_dir():  # else another process has just moved it
                    LOGGER.warning("assistant: %s is in use, it is put aside later", folder)
                    left.append(level)
        state.levels_aside = left
        save_state(project, state)


def assistant_works(project: Path | str, levels: list[dict[str, Any]]) -> bool:
    """Whether this app is answering a question or collected requests on one of the storeys."""
    from samcloud.assistant.service import _key, _level_lock

    return any(_level_lock(_key(Path(project), str(level["id"]))).locked() for level in levels)


__all__ = ["assistant_works", "changed_storeys", "finish_storeys", "save_storeys"]
