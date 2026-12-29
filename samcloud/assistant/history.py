# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Edit history of the AI assistant: accept, undo, and re-apply after a pipeline recompute.

Files in ``<project>/products/assistant/<level_id>/`` (:func:`samcloud.assistant.paths.assistant_dir`):

* ``edits.json`` (version 1)::

      {"version": 1, "edits": [{"id", "timestamp", "prompt", "provider", "model", "ops": [...], "changes": [...],
                                "signatures": {element_id: signature}, "status": "active" | "undone" | "stale",
                                "stale_reason", "source" (optional, e.g. "ai_review"; missing = chat)}]}

  It never holds a key or credential field (they are scrubbed recursively before writing).
  Optional ``"markings"``: places where the user says something is missing (:mod:`samcloud.assistant.markings`).  They
  are not edits: a file with markings only never touches the plan and keeps its time stamp, so no export gets stale.
* ``plan_model.base.json``: the automatic plan the edits are applied on (taken on the first accept and again whenever
  the pipeline rewrote ``plan_model.json``).
* ``state.json``: SHA-256 of the ``plan_model.json`` this module wrote last (plus ``pending_sha256`` while a commit is
  in progress).  A different hash means the pipeline recomputed the plan, unless the plan still equals base + the
  active edits: :func:`ensure_applied` then takes it as the new base and re-applies the active and stale edits.
  Commits write state (pending) -> edits.json -> plan_model.json -> state, so a crash never loses or doubles an edit.

Because a recompute renumbers the ids, every edit's targets are re-resolved by **signature** (kind + geometry with
tolerances), never by id; an edit that no longer applies is marked ``stale`` with a reason, never silently dropped.
Without ``edits.json`` nothing is read or written.  Writes are atomic; a lock file keeps concurrent writers apart.

The model access is pluggable (:class:`~samcloud.assistant.domains.base.HistoryBackend`, from the domain's
``history_backend()``); the default :func:`indoor_backend` is the indoor ``plan_model.json`` described above (the model
file, its base snapshot ``plan_model.base.json`` and the hashes).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
from shapely.geometry import Polygon

from samcloud.assistant.domains.base import HistoryBackend
from samcloud.assistant.edits import FOUND_KEY, LOOSE_OPS, Change, EditError, EditOp, Proposal, diff_plans, find_element, resolve_signature, same_geometry, signature_of, still_fits
from samcloud.assistant.paths import assistant_dir, plan_model_path, storey_gone
from samcloud.assistant.visible_guard import KEY as VISIBLE_KEY
from samcloud.bim.plan_model import OPENING_SIZES, BuildingPlan, PlanFurniture, load_plan_model, save_plan_model

LOGGER = logging.getLogger(__name__)

EDITS_FILENAME = "edits.json"
BASE_FILENAME = "plan_model.base.json"
STATE_FILENAME = "state.json"
LOCK_FILENAME = ".lock"
EDITS_VERSION = 1
SIZES_MARKED = 2  # version of the marks a plan got: 1 (True) = sizes of openings, 2 = also their place and wall thicknesses
LOCK_TIMEOUT_S = 30.0
MAX_PROMPT_LENGTH = 4000
# a dict key containing one of these (case-insensitive) is never written to edits.json
_SECRET_KEY_PARTS = ("key", "token", "secret", "password", "passwd", "authorization", "credential", "bearer")


class HistoryError(EditError):
    """History file problem (outdated proposal, unknown edit, lock timeout)."""


class PlanMissing(HistoryError, FileNotFoundError):
    """The storey has no plan (any more): not computed yet, or put aside because the storey was deleted or detected again."""


def plan_file(project: Path | str, level_id: str) -> Path:
    """``plan_model.json`` of a level; :class:`PlanMissing` with a text for the user when there is none."""
    path = plan_model_path(project, level_id)
    if not path.is_file():
        gone = storey_gone(project, level_id)
        raise PlanMissing("This storey was deleted or detected again." if gone else "This storey has no plan yet.",
                          key="assistant.history.level_gone" if gone else "assistant.history.no_plan")
    return path


@dataclass
class UndoReport:
    edit_id: str
    applied: list[str] = field(default_factory=list)
    stale: list[dict[str, Any]] = field(default_factory=list)
    changed: bool = False


@dataclass
class AcceptReport:
    edit_id: str
    rebased: dict[str, str] = field(default_factory=dict)  # {id in the proposal: id in the current plan}, only changed ids
    notes: list[str] = field(default_factory=list)


@dataclass
class ReapplyReport:
    applied: list[str] = field(default_factory=list)
    stale: list[dict[str, Any]] = field(default_factory=list)
    changed: bool = False


# ----------------------------------------------------------------------------------------------------------- helpers

def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _plan_hash(plan: BuildingPlan) -> str:
    data = plan.to_dict()
    for item in (*data["openings"], *data["walls"]):
        item.pop("edited_sizes", None)  # an edited plan of an older version has no such marks and is the same plan
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    temporary.write_text(text, encoding="utf-8")
    from samcloud.dxf.jobs import replace_with_retry

    replace_with_retry(temporary, path)  # Windows refuses it for the moment another page reads the file


def _read_text(path: Path) -> str:
    """The file; waits a moment when a writer is just replacing it (Windows refuses to open it then)."""
    for _attempt in range(25):
        try:
            return path.read_text(encoding="utf-8")
        except PermissionError:
            time.sleep(0.02)
    return path.read_text(encoding="utf-8")


def _secret_key(name: Any) -> bool:
    lowered = str(name).strip().lower()
    return any(part in lowered for part in _SECRET_KEY_PARTS)


def _redact(text: str) -> str:
    """The prompt with stored keys and ``sk-...`` / ``Bearer ...`` tokens replaced (``samcloud.assistant.credentials``)."""
    try:
        from samcloud.assistant.credentials import redact
    except Exception:  # noqa: BLE001 - without the credentials module no key is stored; tokens are still masked
        import re

        return re.sub(r"(?i)bearer\s+\S+", "Bearer ***", re.sub(r"sk-[A-Za-z0-9_\-]{6,}", "***", text))
    return redact(text)


def _scrub(value: Any) -> Any:
    """Drop every key / credential field (recursively, matched by name part) before anything is written to edits.json."""
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items() if not _secret_key(k)}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_THREAD_LOCK = threading.RLock()


def _try_lock(handle: Any) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(handle: Any) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def refuse_gone_storey(project: Path, level_id: str) -> None:
    if storey_gone(project, level_id):
        raise HistoryError("This storey was deleted or detected again.", key="assistant.history.level_gone")


@contextmanager
def _locked(directory: Path) -> Iterator[None]:
    """Exclusive writer lock (OS file lock on ``.lock``: released by the OS when a writer crashes).  Refuses a deleted
    storey: an old page or a running accept must not create its folder again."""
    with _THREAD_LOCK:
        refuse_gone_storey(directory.parents[2], directory.name)
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / LOCK_FILENAME, "a+b") as handle:
            started = time.monotonic()
            while not _try_lock(handle):
                if time.monotonic() - started > LOCK_TIMEOUT_S:
                    raise HistoryError("Another assistant edit is being saved; try again.", key="assistant.history.locked")
                time.sleep(0.05)
            try:
                yield
            finally:
                _unlock(handle)


# ----------------------------------------------------------------------------------------------------------- History

class History:
    """The edit history of one project level (``backend``: the domain's model access, default indoor plan model)."""

    def __init__(self, project: Path | str, level_id: str, backend: HistoryBackend | None = None) -> None:
        self.project = Path(project)
        self.level_id = str(level_id)
        self.backend = backend if backend is not None else indoor_backend()
        self.directory = assistant_dir(self.project, self.level_id)
        self.data: dict[str, Any] = {"version": EDITS_VERSION, "edits": []}
        self.last_rebase: dict[str, str] = {}  # {old id: new id} of the last accept that was re-applied on a newer plan
        self.last_notes: list[str] = []
        self._cloud: list[Any] = []  # the point cloud of the visibility check, read once

    # -------------------------------------------------------------------------------------------------------- files
    @property
    def edits_path(self) -> Path:
        return self.directory / EDITS_FILENAME

    @property
    def base_path(self) -> Path:
        return self.directory / self.backend.base_filename

    @property
    def state_path(self) -> Path:
        return self.directory / STATE_FILENAME

    @property
    def plan_path(self) -> Path:
        return self.backend.model_path(self.project, self.level_id)

    @classmethod
    def load(cls, project: Path | str, level_id: str, backend: HistoryBackend | None = None) -> "History":
        history = cls(project, level_id, backend)
        history._read()
        return history

    def exists(self) -> bool:
        return self.edits_path.is_file()

    def _read(self) -> None:
        if not self.edits_path.is_file():
            self.data = {"version": EDITS_VERSION, "edits": []}
            return
        data = json.loads(_read_text(self.edits_path))
        if int(data.get("version", 0)) != EDITS_VERSION:
            raise HistoryError(f"Unsupported edits.json version {data.get('version')!r}.", key="assistant.history.version")
        self.data = {"version": EDITS_VERSION, "edits": list(data.get("edits") or [])}
        if isinstance(data.get("markings"), list):
            self.data["markings"] = [dict(item) for item in data["markings"] if isinstance(item, dict)]

    # -------------------------------------------------------------------------------------------------------- writing
    def _write(self) -> None:
        _atomic_write(self.edits_path, json.dumps(_scrub(self.data), indent=1, ensure_ascii=False) + "\n")

    def _write_metadata(self) -> None:
        """:meth:`_write` for data that no export shows: the time stamp stays (a new file is as old as the model), so
        the DXF / IFC do not count as outdated."""
        reference = self.edits_path if self.edits_path.is_file() else self.plan_path
        try:
            stamp = reference.stat().st_mtime_ns
        except OSError:
            stamp = 0
        self._write()
        os.utime(self.edits_path, ns=(stamp, stamp))

    def _save_plan(self, plan: BuildingPlan) -> None:
        self.backend.save(plan, self.plan_path)

    def _write_state(self, plan_hash: str | None, pending: str | None = None, sizes_marked: int = SIZES_MARKED) -> None:
        state: dict[str, Any] = {"plan_model_sha256": plan_hash, "updated": _now(), "sizes_marked": sizes_marked}
        if pending is not None:
            state["pending_sha256"] = pending
        _atomic_write(self.state_path, json.dumps(state, indent=1) + "\n")

    def _commit(self, plan: BuildingPlan) -> None:
        """Crash-safe write order: state (pending hash) -> edits.json -> plan_model.json -> state (final hash).

        A crash in any window leaves a state that :meth:`_sync` resolves: before edits.json the plan still equals base + the
        stored edits; before plan_model.json it is rebuilt from base + edits; before the final state the pending hash
        is recognised.  An edit is therefore never lost and never applied twice.
        """
        self._write_state(_sha256(self.plan_path), self.backend.file_hash(plan))
        self._write()
        self._save_plan(plan)
        self._write_state(_sha256(self.plan_path))

    def _state(self) -> dict[str, Any] | None:
        try:
            state = json.loads(_read_text(self.state_path))
        except (OSError, ValueError):
            return None
        return state if isinstance(state, dict) and state.get("plan_model_sha256") else None

    def _state_hash(self) -> str | None:
        state = self._state()
        return None if state is None else state.get("plan_model_sha256")

    def base_plan(self) -> BuildingPlan | None:
        return self.backend.load(self.base_path) if self.base_path.is_file() else None

    def give_back_base(self) -> None:
        """Write the automatic plan back over the edited one, for a storey whose edits are put aside.  A plan that was
        computed again since is automatic already and stays."""
        if not self.base_path.is_file() or not self.plan_path.is_file():
            return
        with _locked(self.directory):
            state, current = self._state() or {}, _sha256(self.plan_path)
            edited = current in (state.get("plan_model_sha256"), state.get("pending_sha256"))
            if not edited:
                self._read()
                expected = self._expected(self.base_plan())
                edited = expected is not None and self.backend.semantic_hash(expected) == self.backend.semantic_hash(self.current_plan())
            if edited:
                _atomic_write(self.plan_path, _read_text(self.base_path))

    def current_plan(self) -> BuildingPlan:
        return self.backend.load(self.plan_path)

    # ---------------------------------------------------------------------------------------------------------- query
    def edits(self) -> list[dict[str, Any]]:
        return list(self.data["edits"])

    def active_edits(self) -> list[dict[str, Any]]:
        return [edit for edit in self.data["edits"] if edit.get("status") == "active"]

    def stale_edits(self) -> list[dict[str, Any]]:
        return [edit for edit in self.data["edits"] if edit.get("status") == "stale"]

    def edit(self, edit_id: str) -> dict[str, Any]:
        for edit in self.data["edits"]:
            if edit.get("id") == edit_id:
                return edit
        raise HistoryError(f"No assistant edit {edit_id!r}.", key="assistant.history.unknown_edit", params={"id": edit_id})

    def live_request_edit(self, request_id: str | None) -> dict[str, Any] | None:
        """The active or stale edit that was stored for a collected request, None without one (or when it was undone)."""
        return next((edit for edit in self.data["edits"] if request_id and edit.get("request_id") == request_id
                     and edit.get("status") in ("active", "stale")), None)

    # ----------------------------------------------------------------------------------------------------------- sync
    def _visible_cloud(self) -> Any:
        """The project's cloud for :mod:`samcloud.assistant.visible_guard`; None: not readable, removals are refused."""
        if not self._cloud:
            from samcloud.assistant.domains.indoor import IndoorDomain
            from samcloud.assistant.domains.outdoor import OutdoorDomain

            try:
                domain = OutdoorDomain(self.project, self.level_id) if self.backend.kind == "outdoor" else IndoorDomain(self.project, self.level_id)
                self._cloud.append(domain._visible_cloud())
            except Exception as error:  # noqa: BLE001 - an unreadable cloud never stops the pipeline
                LOGGER.warning("assistant: point cloud not readable (%s)", type(error).__name__)
                self._cloud.append(None)
        return self._cloud[0]

    def _expected(self, base: BuildingPlan) -> BuildingPlan | None:
        """base + the active edits (statuses untouched); None when one of them does not apply.  Not guarded: it only tells
        whether the plan on the disk is the one written last."""
        plan = copy.deepcopy(base)
        try:
            for record in self.active_edits():
                plan = reapply_edit(plan, record, backend=self.backend)
        except EditError:
            return None
        return plan

    def _close_rooms(self, plan: BuildingPlan, base: BuildingPlan | None) -> BuildingPlan:
        """``plan`` with its rooms extended to the wall where a wall or opening is gone (:mod:`samcloud.assistant.room_gaps`); a
        room the user drew keeps its outline."""
        return close_rooms(plan, base, edits=self.active_edits(), backend_kind=self.backend.kind)

    def _sync(self, *, cloud: Any | None = None) -> ReapplyReport:
        """Bring plan_model.json, state.json and the base snapshot in line (call under the lock, after ``_read``).

        * hashes agree: nothing to do;
        * the pending hash of an interrupted commit matches: the plan was written, only the state is finalised;
        * otherwise (state missing / corrupt / pending, or the pipeline rewrote the plan): when the current plan equals
          base + the active edits, only state.json is rewritten; after a commit interrupted before plan_model.json it is
          rebuilt from base + edits; anything else is a recompute: the current plan becomes the new base and every active
          or stale edit is re-applied by signature.
        """
        if not self.edits_path.is_file() or not self.plan_path.is_file() or not self.data["edits"]:
            return ReapplyReport()
        current_hash = _sha256(self.plan_path)
        state = self._state()
        active = [str(e["id"]) for e in self.active_edits()]
        if state is not None and not state.get("pending_sha256") and current_hash == state.get("plan_model_sha256"):
            return ReapplyReport(active, [], self._mark_edited_sizes())
        if state is not None and state.get("pending_sha256") and current_hash == state["pending_sha256"]:
            self._write_state(current_hash, sizes_marked=int(state.get("sizes_marked") or 0))
            return ReapplyReport(active, [], self._mark_edited_sizes())
        base = self.base_plan()
        current = self.current_plan()
        if base is not None:
            expected = self._expected(base)
            if expected is not None and self.backend.semantic_hash(current) in (
                    self.backend.semantic_hash(expected), self.backend.semantic_hash(self._close_rooms(expected, base))):
                self._write_state(current_hash, sizes_marked=0)  # the comparison ignores the marks
                return ReapplyReport(active, [], self._mark_edited_sizes())
            if state is not None and state.get("pending_sha256") and current_hash == state.get("plan_model_sha256"):
                # a commit stopped before plan_model.json was written: rebuild from base + the stored edits
                plan, applied, stale = self._rebuild(base, cloud=cloud)
                self._commit(self._close_rooms(plan, base))
                return ReapplyReport(applied, stale, True)
        # the pipeline rewrote plan_model.json: it is the new automatic base
        if base is not None and self.backend.kind == "indoor":
            self._remember_outlines(base)
            self._remember_measurements(base)
        _atomic_write(self.base_path, self.plan_path.read_text(encoding="utf-8"))
        base = self.backend.load(self.base_path)
        plan, applied, stale = self._rebuild(base, cloud=cloud)
        self._commit(self._close_rooms(plan, base))
        LOGGER.info("assistant: re-applied %d edit(s), %d stale, level %s", len(applied), len(stale), self.level_id)
        return ReapplyReport(applied, stale, True)

    def _remember_measurements(self, base: BuildingPlan) -> None:
        """What the scan check measured when an automatic edit of an older version was applied, taken again on the plan it was
        made on while that is still known (``measured``: op index -> :mod:`samcloud.assistant.visible_guard`).  A step the check
        refuses there gets no measurement: it was never backed by the scan.  A deletion from before the exception for loose things
        existed gets it when the points confirm it."""
        records = self.active_edits()
        if all(user_owned(record) or "measured" in record for record in records):
            return
        plan = start = copy.deepcopy(base)
        for record in records:
            trial = copy.deepcopy(record)
            try:
                if user_owned(record):
                    plan = start = self._reapply_parts(plan, trial, cloud=None, start=None)
                    continue
                plan, before = self._reapply_parts(plan, trial, cloud=None, start=start), plan
            except EditError:
                before, trial["refused_ops"] = plan, [{"index": index, "code": VISIBLE_KEY} for index in range(len(record.get("ops") or []))]
            if "measured" not in record and (loose := self._loose_things(before, record, trial["refused_ops"] if "refused_ops" in trial else [], start)):
                for index in loose:
                    record["ops"][index].setdefault("params", {})["because"] = "person_or_movable"
                trial = copy.deepcopy(record)
                plan = self._reapply_parts(before, trial, cloud=None, start=start)
            record.setdefault("measured", trial.get("measured") or {})

    def _loose_things(self, plan: BuildingPlan, record: dict[str, Any], refused: list[dict[str, Any]], start: BuildingPlan) -> list[int]:
        """The refused deletions of furniture whose points are a person or loose things."""
        ops = record.get("ops") or []
        asked = [item["index"] for item in refused if item.get("code") == VISIBLE_KEY and ops[item["index"]].get("op") == "delete_furniture"
                 and not (ops[item["index"]].get("params") or {}).get("because")]
        found = []
        for index in asked:
            trial = {**copy.deepcopy(record), "ops": [copy.deepcopy(ops[index])]}
            trial.pop("refused_ops", None)
            trial["ops"][0].setdefault("params", {})["because"] = "person_or_movable"
            try:
                self._reapply_parts(plan, trial, cloud=None, start=start)
            except EditError:
                continue
            found.append(index)
        return found

    def _remember_outlines(self, base: BuildingPlan) -> None:
        """Give the rooms an older version stored with centre and area alone their outline, while the plan they were taken from
        is still known: by its floor a room is found again when the new computation drew it a little differently."""
        for record in self.stale_edits():
            for data in record.get("ops") or []:
                for element_id in _ids_in(data.get("params") or {}) - set(record.get("signatures") or {}) if data.get("op") == "align_walls_to_line" else ():
                    if (signature := _signature_before(record, element_id)) is not None:
                        record.setdefault("signatures", {})[element_id] = signature
        plan = base
        for record in self.active_edits():
            stored = [(record.get("signatures") or {}).items(), *(((op.get("params") or {}).get("_refs") or {}).items() for op in record.get("ops") or [])]
            for element_id, signature in (item for items in stored for item in items):
                if isinstance(signature, dict) and signature.get("kind") == "room" and not signature.get("outline"):
                    now = signature_of(plan, element_id) or {}
                    if now.get("outline") and all(now.get(name) == signature.get(name) for name in ("center", "area_m2")):
                        signature["outline"] = now["outline"]
                if isinstance(signature, dict) and signature.get("kind") == "furniture" and "instance_id" not in signature:
                    now = signature_of(plan, element_id) or {}
                    if now.get("instance_id") is not None and all(now.get(name) == signature.get(name) for name in ("center", "size_m")):
                        signature["instance_id"] = now["instance_id"]
            for data in record.get("ops") or []:  # walls an older version stored by their id alone
                if data.get("op") == "align_walls_to_line":
                    for element_id in sorted(_ids_in(data.get("params") or {}) - set(record.get("signatures") or {})):
                        signature = _signature_before(record, element_id) or signature_of(plan, element_id)
                        if signature is not None:
                            record.setdefault("signatures", {})[element_id] = signature
            try:
                plan = reapply_edit(plan, record, backend=self.backend)
            except EditError:
                continue

    def _mark_edited_sizes(self) -> bool:
        """Give a plan edited before a mark of ``edited_sizes`` existed the marks its active edits set when they are replayed, so
        that it is built like the same plan rebuilt by an undo.

        Only once per plan and version of the marks (``sizes_marked`` in state.json) and only the marks: the plan itself is not
        recomputed.
        """
        if int((self._state() or {}).get("sizes_marked") or 0) >= SIZES_MARKED:
            return False
        records = self.active_edits()
        if not any((op.get("params") or {}).get(name) is not None for edit in records for op in edit.get("ops") or [] for name in (*OPENING_SIZES, "thickness_m", "shift_m")):
            return False
        replayed, plan = self.base_plan(), self.current_plan()
        if replayed is None or not hasattr(plan, "openings"):
            return False
        for record in records:
            try:
                replayed = reapply_edit(replayed, record, backend=self.backend)
            except EditError:
                try:  # like a rebuild: the parts that still apply
                    replayed = _replay_by_parts(replayed, record, [], cloud=None, backend=self.backend, visible=None).plan
                except EditError:
                    continue
        wanted, changed = {opening.id: opening for opening in replayed.openings}, False
        for opening in plan.openings:
            other = wanted.get(opening.id)
            marks = [name for name in OPENING_SIZES if name in opening.edited_sizes
                     or (other is not None and name in other.edited_sizes and _same_size(getattr(other, name), getattr(opening, name)))]
            changed |= marks != opening.edited_sizes
            opening.edited_sizes = marks
        thick = {wall.id: float(wall.thickness_m) for wall in replayed.walls if wall.edited_sizes}
        for wall in plan.walls:
            if not wall.edited_sizes and abs(thick.get(wall.id, math.inf) - float(wall.thickness_m)) <= 1e-6:
                wall.edited_sizes, changed = ["thickness_m"], True
        if not changed:
            self._write_state(_sha256(self.plan_path))
            return False
        before = _sha256(self.plan_path)
        self._commit(plan)
        from samcloud.dxf.ai_review import keep_review_stamp

        keep_review_stamp(self.project, self.level_id, before)
        return True

    def _reapply_parts(self, plan: BuildingPlan, record: dict[str, Any], *, cloud: Any | None, start: BuildingPlan | None) -> BuildingPlan:
        """``plan`` with the parts of a stored edit that still apply; the others are kept in the record (``refused_ops``, each with
        its reason; ``changes`` then tells what is left, the full list waits in ``all_changes``).  With ``start`` (automatic edits)
        an op that would take away what the scan shows is such a part.  Outdoor edits that make a new element apply as a whole."""
        ops = record.get("ops") or []
        visible = None if start is None else (self._visible_cloud, start)
        refused: list[dict[str, Any]] = []
        if self.backend.kind == "indoor":
            proposal = _replay_by_parts(plan, record, refused, cloud=cloud, backend=self.backend, visible=visible)
        else:
            whole = start is None or any(str(op.get("op")).startswith("add_") or (op.get("params") or {}).get("_created_ids") for op in ops)
            proposal, _mapping = _replay_with_mapping(plan, record, cloud=cloud, backend=self.backend, visible=visible, refused=None if whole else refused)
        if refused:
            record["refused_ops"] = refused
            record["all_changes"] = record.get("changes") or []
            record["changes"] = [change.to_dict() for change in proposal.changes]  # with the ids of the current plan
        if visible is not None and self.backend.kind == "indoor" and "measured" not in record:
            record["measured"] = proposal.measured
        return proposal.plan

    def _rebuild(self, base: BuildingPlan, *, cloud: Any | None = None) -> tuple[BuildingPlan, list[str], list[dict[str, Any]]]:
        """base + every active or stale edit in order; stale edits that apply again turn active, failing ones stale.

        An automatic edit is measured again: it goes stale when it would take away what the scan shows now, also because the
        edit that replaced the element was taken back.  What the user decided is no loss of a later automatic edit."""
        plan = start = copy.deepcopy(base)
        applied: list[str] = []
        stale: list[dict[str, Any]] = []
        for record in self.data["edits"]:
            if record.get("status") not in ("active", "stale"):
                continue
            try:
                record.pop("refused_ops", None)
                if "all_changes" in record:
                    record["changes"] = record.pop("all_changes")
                if user_owned(record):
                    plan = start = self._reapply_parts(plan, record, cloud=cloud, start=None)
                else:
                    plan = self._reapply_parts(plan, record, cloud=cloud, start=start)
            except EditError as error:
                record["status"] = "stale"
                record["stale_reason"] = error.message
                record["stale_code"] = error.key
                stale.append({"id": record["id"], "reason": error.message, "key": error.key, "params": dict(error.params)})
                continue
            record["status"] = "active"
            record["stale_reason"] = None
            record.pop("stale_code", None)
            applied.append(str(record["id"]))
        return plan, applied, stale

    # --------------------------------------------------------------------------------------------------------- accept
    def accept(self, proposal: Proposal, *, prompt: str, provider: str, model: str) -> str:
        """Store the proposal as a new active edit and write the edited ``plan_model.json``; returns the edit id.

        A proposal made on an older plan (another accept, an undo or a recompute since) is re-applied by signature onto
        the current plan; when that fails, :class:`HistoryError` ``assistant.history.outdated`` (or ``ambiguous``) is
        raised.  Ids that changed on the way are in :attr:`last_rebase` / :attr:`last_notes` (see :meth:`accept_with_report`).
        """
        return self.accept_with_report(proposal, prompt=prompt, provider=provider, model=model).edit_id

    def accept_with_report(self, proposal: Proposal, *, prompt: str, provider: str, model: str,
                           source: str | None = None, photos: list[str] | None = None,
                           request_id: str | None = None) -> AcceptReport:
        """Like :meth:`accept`, returning ``AcceptReport(edit_id, rebased {old id: new id}, notes)`` for the UI.

        ``source`` (optional) tells who made the edit, e.g. ``"ai_review"`` for the automatic review; it is stored as
        ``"source"`` in the edit record (records without it come from the chat).  ``photos``: ids of the user's own
        photos of that question (:mod:`samcloud.assistant.user_photos`), stored as ``"user_photos"``.  ``request_id``: the
        collected request (:mod:`samcloud.assistant.request_queue`) this edit belongs to, written with the edit itself;
        a request whose edit is already stored is never applied a second time (its edit id is returned)."""
        self.last_rebase = {}
        self.last_notes = []
        if not proposal.ops:
            raise HistoryError("The proposal holds no edit.", key="assistant.history.empty")
        with _locked(self.directory):
            self._read()
            if not self.plan_path.is_file():
                raise HistoryError(f"{self.plan_path.name} of this level is missing.", key="assistant.history.no_plan")
            if self.edits_path.is_file():
                self._sync()
            done = self.live_request_edit(request_id)
            if done is not None:
                return AcceptReport(str(done["id"]))
            if not self.base_path.is_file() or not self.active_edits() and not self.stale_edits():
                # no edit is applied: the current plan is the automatic base
                _atomic_write(self.base_path, self.plan_path.read_text(encoding="utf-8"))
            current = self.current_plan()
            ops = [op.to_dict() for op in proposal.ops]
            plan, changes, signatures, notes = proposal.plan, proposal.changes, proposal.signatures, proposal.notes
            rebase: dict[str, str] = {}
            visible = (self._visible_cloud, current) if source else None  # an automatic edit is never stored unmeasured
            changed = self.backend.semantic_hash(current) != self.backend.semantic_hash(proposal.base)
            measured = _measured(getattr(proposal, "visible_passed", None))
            if not changed and visible and getattr(proposal, "visible_cloud", None) is None:
                try:
                    checked = _replay(current, {"ops": ops, "signatures": proposal.signatures}, backend=self.backend, visible=visible)
                    measured = _measured(getattr(checked, "visible_passed", None))
                except HistoryError:
                    raise
                except EditError as error:
                    raise HistoryError(error.message, key=error.key, params=dict(error.params)) from error
            if changed:
                try:
                    rebased, mapping = _replay_with_mapping(current, {"ops": ops, "signatures": proposal.signatures},
                                                            backend=self.backend, visible=visible)
                except HistoryError:
                    raise
                except EditError as error:
                    raise HistoryError(f"The plan changed since the proposal was made ({error.message}); ask again.",
                                       key="assistant.history.outdated", params=dict(error.params)) from error
                ops = [op.to_dict() for op in rebased.ops]
                measured = _measured(getattr(rebased, "visible_passed", None))
                plan, changes, signatures, notes = rebased.plan, rebased.changes, rebased.signatures, list(rebased.notes)
                rebase = {old: new for old, new in mapping.items() if old != new}
                if rebase:
                    notes.append("re-applied on the current plan, ids changed: " + ", ".join(f"{old} -> {new}" for old, new in rebase.items()))
            marks = {opening.id: opening.edited_sizes for opening in getattr(current, "openings", [])}
            thick = {wall.id for wall in getattr(current, "walls", []) if wall.edited_sizes}
            for wall in getattr(plan, "walls", []):
                wall.edited_sizes = wall.edited_sizes or (["thickness_m"] if wall.id in thick else [])
            for opening in getattr(plan, "openings", []):  # a proposal made on the plan before it got its marks
                opening.edited_sizes = [name for name in OPENING_SIZES if name in opening.edited_sizes or name in marks.get(opening.id, [])]
            edit_id = f"E{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
            record = {
                "id": edit_id, "timestamp": _now(), "prompt": _redact(str(prompt or ""))[:MAX_PROMPT_LENGTH],
                "provider": str(provider or ""), "model": str(model or ""), "ops": ops,
                "changes": [change.to_dict() for change in changes], "signatures": copy.deepcopy(signatures),
                "notes": list(notes), "status": "active", "stale_reason": None,
            }
            if rebase:
                record["rebased"] = dict(rebase)
            if source:
                record["source"] = str(source)[:40]
                if self.backend.kind == "indoor":
                    record["measured"] = measured
            if request_id:
                record["request_id"] = str(request_id)
            self._link_user_input(record, photos)
            self.data["edits"].append(record)
            self._commit(self._close_rooms(plan, self.base_plan()))
            self.last_rebase = dict(rebase)
            self.last_notes = list(notes)
            return AcceptReport(edit_id, dict(rebase), list(notes))

    # ------------------------------------------------------------------------------------------------------- markings
    def _link_user_input(self, record: dict[str, Any], photos: list[str] | None) -> None:
        """Note on a new edit what the user specified: the markings its ops used (they count as done) and the photos."""
        used = [dict(op["params"]["_marking"]) for op in record["ops"]
                if isinstance((op.get("params") or {}).get("_marking"), dict)]
        if used:
            from samcloud.assistant.markings import only_from_user

            if any(only_from_user(op) for op in record["ops"]):
                record["user_specified"] = True
            record["markings"] = list({str(item.get("id")): item for item in used}.values())
            ids = {str(item.get("id")) for item in used}
            for marking in self.data.get("markings") or []:
                if str(marking.get("id")) in ids:
                    marking["edit_id"] = record["id"]
        if photos:
            record["user_photos"] = [str(item) for item in photos]

    def open_markings(self) -> list[dict[str, Any]]:
        """The user's markings that no active edit has fulfilled yet (an undone edit opens its markings again)."""
        done = {str(edit["id"]) for edit in self.data["edits"] if edit.get("status") in ("active", "stale")}
        return [copy.deepcopy(item) for item in self.data.get("markings") or [] if str(item.get("edit_id") or "") not in done]

    def add_marking(self, marking: dict[str, Any]) -> dict[str, Any]:
        """Store a new marking and return it with its id (``M1``, ``M2`` ...; ids are never used twice)."""
        with _locked(self.directory):
            self._read()
            items = self.data.setdefault("markings", [])
            used = [int(str(item.get("id"))[1:]) for item in items if str(item.get("id"))[1:].isdigit()]
            marking = {**marking, "id": f"M{max(used, default=0) + 1}", "created": _now()}
            items.append(marking)
            self._write_metadata()
            return copy.deepcopy(marking)

    def remove_marking(self, marking_id: str) -> None:
        """Delete an open marking; one that an edit used stays as part of the history."""
        with _locked(self.directory):
            self._read()
            opened = {str(item["id"]) for item in self.open_markings()}
            items = self.data.get("markings") or []
            kept = [item for item in items if str(item.get("id")) != str(marking_id) or str(item.get("id")) not in opened]
            if len(kept) != len(items):
                self.data["markings"] = kept
                self._write_metadata()

    # ----------------------------------------------------------------------------------------------------------- undo
    def undo(self, edit_id: str, *, cloud: Any | None = None) -> UndoReport:
        """Undo one edit: rebuild = base + the remaining edits in order (after a recompute the new plan is the base)."""
        with _locked(self.directory):
            self._read()
            record = self.edit(edit_id)
            if record.get("status") not in ("active", "stale"):
                raise HistoryError(f"Edit {edit_id} is not active.", key="assistant.history.not_active", params={"id": edit_id})
            self._sync(cloud=cloud)
            record = self.edit(edit_id)
            base = self.base_plan()
            if base is None:
                raise HistoryError("The base plan snapshot is missing.", key="assistant.history.no_base")
            record["status"] = "undone"
            record["undone_at"] = _now()
            plan, applied, stale = self._rebuild(base, cloud=cloud)
            self._commit(self._close_rooms(plan, base))
            return UndoReport(edit_id, applied, stale, True)

    # ------------------------------------------------------------------------------------------------------- metadata
    def annotate(self, edit_id: str, **fields: Any) -> dict[str, Any]:
        """Store extra metadata on one edit record (e.g. ``auto`` = the Auto apply verdict, ``feedback`` = the user's
        "better / not better"); the plan and the edit's ops stay untouched.  Values are scrubbed like every record.
        Returns a copy of the updated record; raises ``assistant.history.unknown_edit`` for an unknown id."""
        reserved = {"id", "ops", "changes", "signatures", "status", "timestamp"}
        with _locked(self.directory):
            self._read()
            record = self.edit(str(edit_id))
            for key, value in fields.items():
                if key in reserved:
                    continue
                record[str(key)] = _scrub(copy.deepcopy(value))
            self._write_metadata()
            return copy.deepcopy(record)

    # ----------------------------------------------------------------------------------------------------------- lock
    def is_locked(self) -> bool:
        """Whether an assistant writer holds this level's lock right now (thread lock or OS file lock); never waits."""
        return history_locked(self.project, self.level_id)

    # -------------------------------------------------------------------------------------------------------- reapply
    def ensure_applied(self, *, cloud: Any | None = None) -> ReapplyReport:
        if not self.edits_path.is_file():
            return ReapplyReport()
        with _locked(self.directory):
            self._read()
            return self._sync(cloud=cloud)


def _file_hash_of(plan: BuildingPlan) -> str:
    """SHA-256 of the bytes ``save_plan_model`` writes for ``plan`` (compact JSON, ASCII, no newline)."""
    return hashlib.sha256(json.dumps(plan.to_dict(), separators=(",", ":")).encode("utf-8")).hexdigest()


def map_ids(value: Any, mapping: dict[str, str]) -> Any:
    """``value`` with every string that is an id of ``mapping`` replaced (parameters like a host wall)."""
    if isinstance(value, str):
        return mapping.get(value, value)
    if isinstance(value, dict):
        return {key: item if str(key).startswith("_") else map_ids(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [map_ids(item, mapping) for item in value]
    return value


def user_owned(record: dict[str, Any]) -> bool:
    """The user decided this edit: it comes from the chat or a request of the user (no ``source``), or the user confirmed an
    automatic edit as better.  Everything else was accepted automatically and must stay backed by the scan."""
    return not record.get("source") or (record.get("feedback") or {}).get("value") == "better"


def close_rooms(
    plan: BuildingPlan,
    base: BuildingPlan | None,
    *,
    edits: Iterable[dict[str, Any]] = (),
    extra_ops: Iterable[Any] = (),
    backend_kind: str = "indoor",
) -> BuildingPlan:
    """``plan`` with its rooms extended to the wall where a wall or opening is gone (:mod:`samcloud.assistant.room_gaps`);
    a room the user drew keeps its outline."""
    if backend_kind != "indoor" or base is None:
        return plan
    from samcloud.assistant.room_gaps import close_room_gaps, drop_covered_walls

    drawn = [
        (op.get("params") or {}).get("outline")
        for record in edits
        if user_owned(record)
        for op in record.get("ops") or []
        if op.get("op") == "set_room_polygon"
    ]
    for op in extra_ops:
        name = op.get("op") if isinstance(op, dict) else getattr(op, "op", None)
        params = op.get("params") if isinstance(op, dict) else getattr(op, "params", None)
        if name == "set_room_polygon" and isinstance(params, dict):
            drawn.append(params.get("outline"))
    closed = copy.deepcopy(plan)
    drop_covered_walls(closed, base)
    close_room_gaps(closed, base, [Polygon(outline).buffer(0) for outline in drawn if outline and len(outline) >= 3])
    return closed


def _replay(plan: BuildingPlan, record: dict[str, Any], *, cloud: Any | None = None,
            backend: HistoryBackend | None = None, visible: tuple[Any, Any] | None = None) -> Proposal:
    """A proposal with one stored edit replayed on ``plan`` (targets re-resolved by signature)."""
    return _replay_with_mapping(plan, record, cloud=cloud, backend=backend, visible=visible)[0]


def _replay_with_mapping(plan: BuildingPlan, record: dict[str, Any], *, cloud: Any | None = None,
                         backend: HistoryBackend | None = None,
                         visible: tuple[Any, Any] | None = None,
                         refused: list[dict[str, Any]] | None = None) -> tuple[Proposal, dict[str, str]]:
    """(proposal, {old id: new id}) of one stored edit replayed on ``plan``; targets re-resolved strictly by signature.

    ``visible`` = (function that returns the cloud, model the losses are measured against): the edit is refused when it
    takes away what the scan shows (:mod:`samcloud.assistant.visible_guard`).  With a list ``refused`` only the op concerned
    is left out and noted there, as long as another op remains.

    Raises :class:`HistoryError` ``assistant.history.ambiguous`` when a target matches two elements about equally well,
    ``EditError`` ``assistant.history.element_gone`` when it matches none.
    """
    backend = backend if backend is not None else indoor_backend()
    left_out = {item.get("index") for item in record.get("refused_ops") or [] if not item.get("entry")}
    entries = {(item.get("index"), item["entry"]) for item in record.get("refused_ops") or [] if item.get("entry")}
    kept = [data for index, data in enumerate(record.get("ops") or []) if index not in left_out]
    needed = _names_of(kept)
    signatures = {key: value for key, value in (record.get("signatures") or {}).items() if not left_out or key in needed}
    mapping: dict[str, str] = {}
    already_gone: set[str] = set()
    for old_id, signature in signatures.items():
        try:
            new_id = backend.resolve_signature(plan, signature, preferred_id=old_id, strict=True)
        except EditError as error:
            raise HistoryError(error.message, key="assistant.history.ambiguous", params=dict(error.params)) from error
        targeting = [data for data in kept if isinstance(data, dict) and data.get("target") == old_id]
        if new_id is not None and backend.kind == "indoor" and any(not still_fits(plan, new_id, signature, data) for data in targeting):
            raise EditError(f"Element {old_id} of this edit has another shape now.", key="assistant.history.element_changed", params={"id": old_id})
        if new_id is None:
            if targeting and all(str(data.get("op") or "").startswith("delete_") for data in targeting):
                already_gone.add(old_id)  # Deleting an element the recompute no longer has is already done (the
                continue                 # edit's other ops still apply; an edit with nothing else is stale as before)
            raise EditError(f"Element {old_id} of this edit is no longer in the plan.", key="assistant.history.element_gone", params={"id": old_id})
        mapping[old_id] = new_id
    ops = [data for data in kept if isinstance(data, dict)]
    if already_gone and all(data.get("target") in already_gone for data in ops):
        gone = sorted(already_gone)[0]  # nothing of this edit is left to do: reported as before (stale, element gone)
        raise EditError(f"Element {gone} of this edit is no longer in the plan.", key="assistant.history.element_gone", params={"id": gone})
    if len(set(mapping.values())) != len(mapping):
        raise HistoryError("Two targets of this edit now match the same element.", key="assistant.history.ambiguous")
    proposal = backend.new_proposal(plan)
    fresh: set[str] = set()  # made by this edit
    if visible is not None:
        proposal.visible_cloud, proposal.visible_start = visible
    for index, data in enumerate(record.get("ops") or []):
        if index in left_out or isinstance(data, dict) and data.get("target") in already_gone:
            continue
        op = backend.op_from_dict(_without_entries(data, {entry for at, entry in entries if at == index}))
        if op.target is not None:
            op.target = mapping.get(op.target, op.target)
        op.params = _with_new_ids(op.params, mapping, fresh)
        created = list(op.params.pop("_created_ids", []) or [])
        proposal.visible_settled = (record.get("measured") or {}).get(str(index)) or []
        try:
            changes = proposal.apply(op, cloud=cloud, replay=True)
        except EditError as error:
            if refused is None or not str(error.key or "").startswith(VISIBLE_KEY) or len(refused) + 1 >= len(record["ops"]):
                raise
            refused.append({"index": index, "op": op.op, "target": data.get("target"), "reason": error.message, "code": error.key})
            continue
        for old_id, change in zip(created, [c for c in changes if c.change == "added"]):
            mapping[old_id] = change.element_id
            fresh.add(old_id)
    return proposal, mapping


def _measured(passed: dict[int, list[dict[str, Any]]] | None) -> dict[str, list[dict[str, Any]]]:
    return {str(index): entries for index, entries in (passed or {}).items() if entries}


MOVED_ANEW_M = 0.02  # from here on another start is no rounding


def _to_the_same_place(plan: BuildingPlan, op: EditOp, signature: dict[str, Any] | None) -> None:
    """The first move of a piece the new computation placed differently ends where it ended when the edit was made: that place was
    measured or seen, the way there was not."""
    now = signature_of(plan, str(op.target)) or {}
    if not signature or not signature.get("center") or not now.get("center"):
        return
    aside = [float(a) - float(b) for a, b in zip(signature["center"], now["center"])]
    way = [round(float(op.params.get(name) or 0.0) + value, 4) for name, value in zip(("dx_m", "dy_m"), aside)]
    if math.hypot(*aside) > MOVED_ANEW_M and math.hypot(*way) > 0.001:
        op.params["dx_m"], op.params["dy_m"] = way


def _signature_before(record: dict[str, Any], element_id: str) -> dict[str, Any] | None:
    """The signature of a wall as it was before an edit changed it, from the change the edit stored."""
    for change in record.get("changes") or []:
        before = change.get("before") or {}
        if change.get("element_id") == element_id and change.get("kind") == "wall" and len(before.get("centreline") or ()) >= 2:
            line = before["centreline"]
            return {"kind": "wall", "p0": list(line[0]), "p1": list(line[-1]), "thickness_m": before["thickness_m"],
                    "length_m": round(math.dist(line[0], line[-1]), 3)}
    return None


def _gone_for_good(plan: BuildingPlan, signature: dict[str, Any], element_id: str, backend: HistoryBackend) -> bool:
    try:
        return backend.resolve_signature(plan, signature, preferred_id=element_id, strict=True) is None and _already_gone(plan, signature)
    except EditError:
        return False


def _already_gone(plan: BuildingPlan, signature: dict[str, Any]) -> bool:
    """Nothing of its kind has its middle where the element stood: a deletion is fulfilled, whatever became of it."""
    from samcloud.assistant.edits import _collection, _element_id

    kind = str(signature.get("kind"))
    for element in _collection(plan, kind):
        now = signature_of(plan, _element_id(element)) or {}
        if kind == "wall":
            a, b = np.asarray(signature["p0"], float), np.asarray(signature["p1"], float)
            length = max(float(np.linalg.norm(b - a)), 1e-9)
            u, middle = (b - a) / length, (np.asarray(now["p0"], float) + np.asarray(now["p1"], float)) / 2.0 - a
            inside = float(now["length_m"]) <= 1.5 * length and 0.0 <= middle @ u <= length and abs(float(middle @ np.asarray((-u[1], u[0])))) <= float(signature["thickness_m"]) / 2.0
        elif kind in ("opening", "furniture") and signature.get("center") and now.get("center"):
            size = float(signature["width_m"]) if kind == "opening" else min(signature["size_m"])
            inside = math.dist(signature["center"], now["center"]) <= size / 2.0
        else:
            return False
        if inside:
            return False
    return True


ELEMENT_ID = re.compile(r"[A-Z]{1,3}\d{2,}")


def _ids_in(value: Any) -> set[str]:
    """The ids of other elements in the parameters of an op (not in the internal ``_`` fields)."""
    if isinstance(value, dict):
        return set().union(*(_ids_in(item) for key, item in value.items() if not str(key).startswith("_")))
    if isinstance(value, list):
        return set().union(*map(_ids_in, value))
    return {value} if isinstance(value, str) and ELEMENT_ID.fullmatch(value) else set()


def _with_new_ids(params: dict[str, Any], mapping: dict[str, str], fresh: set[str]) -> dict[str, Any]:
    """The parameters with the ids of the current plan.  An id stored with its own signature (``_refs``) stays: the op finds it by
    that, and its new id could be the old id of another element of the same op."""
    refs = params.get("_refs") if isinstance(params.get("_refs"), dict) else {}
    id_map = {old: new for old, new in mapping.items() if old in fresh or old not in refs}
    mapped = map_ids(params, id_map)
    if "_joins" in params:
        joins = params["_joins"]
        if isinstance(joins, str):
            mapped["_joins"] = id_map.get(joins, joins)
        elif isinstance(joins, dict):
            mapped["_joins"] = {mapping.get(str(k), str(k)): id_map.get(str(v), str(v)) for k, v in joins.items()}
    return mapped


def _names_of(ops: list[Any]) -> set[str]:
    """The ids these ops name: targets, elements they refer to, elements they made."""
    names: set[str] = set()
    for data in ops:
        if isinstance(data, dict):
            params = data.get("params") or {}
            names |= {str(item) for item in (data.get("target"), *(params.get("_created_ids") or [])) if item} | _ids_in(params)
    return names


def _without_entries(data: dict[str, Any], dropped: set[str]) -> dict[str, Any]:
    """A stored op without some of the rooms it renames."""
    data = copy.deepcopy(data)
    if dropped:
        data["params"]["names"] = [entry for entry in data["params"]["names"] if str(entry.get("id")) not in dropped]
    return data


REPLACED_SHARE = 0.3  # new elements that cover this much of an element that stays were meant to take its place


def _same_size(a: Any, b: Any) -> bool:
    return a == b if a is None or b is None else bool(np.allclose(a, b, rtol=0.0, atol=1e-6))


def _replay_by_parts(plan: BuildingPlan, record: dict[str, Any], refused: list[dict[str, Any]], *, cloud: Any | None,
                     backend: HistoryBackend, visible: tuple[Any, Any] | None) -> Proposal:
    """A stored edit replayed op by op: one that no longer applies is left out and noted in ``refused`` with its reason, and with it
    only what depends on it.  Ops depend on each other when they name the same element or one the other made.  A deletion the scan
    refutes is left out alone, with the new elements that were to take its place.  Raises the first error when nothing is left."""
    ops = record.get("ops") or []
    names = [_names_of([data]) for data in ops]
    made = [bool(isinstance(data, dict) and (str(data.get("op")).startswith("add_") or (data.get("params") or {}).get("_created_ids"))) for data in ops]
    deletes = [isinstance(data, dict) and str(data.get("op")).startswith("delete_") for data in ops]
    signatures = record.get("signatures") or {}
    first: EditError | None = None
    stays: list[str] = []  # elements the scan shows, their deletion is left out

    def leave_out(index: int, error: EditError, **more: Any) -> None:
        nonlocal first
        first = first or error
        if not any(item["index"] == index and (not item.get("entry") or item.get("entry") == more.get("entry")) for item in refused):
            data = ops[index] if isinstance(ops[index], dict) else {}
            refused.append({"index": index, "op": str(data.get("op")), "target": data.get("target"), "reason": error.message, "code": error.key, **more})

    while True:  # every round leaves out at least one more op or room
        out = {item["index"] for item in refused if not item.get("entry")}
        if len(out) == len(ops):
            assert first is not None
            raise first
        if all(deletes) and all((sig := signatures.get(ops[index].get("target"))) and sig.get("kind") in ("wall", "opening", "furniture")
                                and _gone_for_good(plan, sig, ops[index]["target"], backend) for index in range(len(ops)) if index not in out):
            done = backend.new_proposal(plan)  # the new computation no longer makes what this edit took away
            done.measured = {}
            return done
        entries = {(item["index"], item["entry"]) for item in refused if item.get("entry")}
        before = len(refused)
        mapping: dict[str, str] = {}
        gone: set[str] = set()
        fresh: set[str] = set()  # made by this edit
        shapes: list[tuple[int, Any]] = []
        proposal = backend.new_proposal(plan)
        proposal.measured = {}
        if visible is not None:
            proposal.visible_cloud, proposal.visible_start = visible
        for old_id in (key for index in range(len(ops)) if index not in out for key in [*signatures] if key in names[index]):
            if old_id in mapping or old_id in gone:
                continue
            try:
                new_id = backend.resolve_signature(plan, signatures[old_id], preferred_id=old_id, strict=True)
            except EditError as error:
                failed: EditError | None = HistoryError(error.message, key="assistant.history.ambiguous", params=dict(error.params))
            else:
                failed = None if new_id is not None else EditError(f"Element {old_id} of this edit is no longer in the plan.", key="assistant.history.element_gone", params={"id": old_id})
                rival = next((key for key, value in mapping.items() if value == new_id), None)
                if new_id is not None and rival is not None:
                    failed = HistoryError("Two targets of this edit now match the same element.", key="assistant.history.ambiguous")
                    for index in range(len(ops)):
                        if index not in out and rival in names[index]:
                            leave_out(index, failed)
            users = [index for index in range(len(ops)) if index not in out and old_id in names[index]]
            if failed is None:
                mapping[old_id] = new_id
                if not same_geometry(plan, new_id, signatures[old_id]):  # a rename or the same end of a longer wall still fits
                    changed = EditError(f"Element {old_id} of this edit has another shape now.", key="assistant.history.element_changed", params={"id": old_id})
                    for index in users:
                        if ops[index].get("target") != old_id and ops[index].get("op") not in LOOSE_OPS or not still_fits(plan, new_id, signatures[old_id], ops[index]):
                            leave_out(index, changed)
            elif failed.key == "assistant.history.element_gone" and all(deletes[index] for index in users):
                gone.add(old_id)  # deleted already
                first = first or failed
            else:
                for index in users:
                    if ops[index].get("op") == "rename_rooms_bulk":
                        continue  # says itself which of its rooms is missing
                    leave_out(index, failed)
        if len(refused) > before:
            continue
        applied = 0
        moved: set[Any] = set()
        waiting: set[int] = set()  # refuted deletions of openings, tried again when the opening beside them has its new size
        order = [index for index in range(len(ops)) if index not in out and not (deletes[index] and ops[index].get("target") in gone)]
        for index in order:  # grows by the waiting deletions
            data = ops[index]
            op = backend.op_from_dict(_without_entries(data, {entry for at, entry in entries if at == index}))
            if op.target is not None:
                op.target = mapping.get(op.target, op.target)
            created = list(op.params.pop("_created_ids", []) or [])
            if isinstance(op.params.get("_item"), dict) and _takes_place(proposal.plan, op, {mapping.get(ops[at].get("target")) for at in range(len(ops)) if deletes[at] and at not in out}):
                op.params["_beside"] = True  # the edit takes the piece there away itself, after this op
            unknown = sorted(_ids_in(op.params) - mapping.keys() - (op.params.get("_refs") or {}).keys())
            op.params = _with_new_ids(op.params, mapping, fresh)
            try:
                if unknown:  # stored without anything to find it by: the id may be another element's now
                    raise EditError(f"Element {unknown[0]} of this edit cannot be found again.", key="assistant.history.element_gone", params={"id": unknown[0]})
                proposal.visible_settled = (record.get("measured") or {}).get(str(index)) or []
                proposal.visible_wait = any(isinstance(ops[other], dict) and ops[other].get("target") == data.get("target") is not None
                                            for other in order[order.index(index) + 1:])
                if op.op == "move_furniture" and data.get("target") not in moved:
                    moved.add(data.get("target"))
                    _to_the_same_place(plan, op, signatures.get(data.get("target")))
                changes = proposal.apply(op, cloud=cloud, replay=True)
                if visible is not None and (passed := proposal.visible_passed.get(len(proposal.ops) - 1)):
                    proposal.measured[str(index)] = passed
            except EditError as error:
                if (data.get("op") == "delete_opening" and index not in waiting and str(error.key or "").startswith(VISIBLE_KEY)
                        and any(other not in out and ops[other].get("op") == "set_opening" for other in range(index + 1, len(ops)))):
                    waiting.add(index)
                    order.append(index)
                    continue
                missing = str((error.params or {}).get("id") or "")
                listed = [str(entry.get("id")) for entry in (data.get("params") or {}).get("names") or []] if data.get("op") == "rename_rooms_bulk" else []
                if missing in listed and len(listed) - sum(at == index for at, _entry in entries) > 1:
                    leave_out(index, error, entry=missing)
                    break
                leave_out(index, error)
                if deletes[index] and str(error.key or "").startswith(VISIBLE_KEY):
                    stays.append(str(op.target))
                    continue  # the others go on
                for other in range(len(ops)):  # half of what was done to the shape of one element is not what was decided; its name is
                    if other != index and other not in out and names[other] & names[index] and (made[index] or ops[other].get("op") not in LOOSE_OPS):
                        leave_out(other, error)
                if visible is None and made[index] and error.key != FOUND_KEY:  # the user replaced something: nothing measures that the old one must stay
                    for other in (other for other in range(len(ops)) if deletes[other] and other not in out):
                        leave_out(other, error)
                break
            applied += 1
            shapes += [(index, _shape_of(proposal.plan, change.element_id)) for change in changes if change.change == "added" or change.kind == "room" and change.change != "removed"]
            for old_id, change in zip(created, [c for c in changes if c.change == "added"]):
                mapping[old_id] = change.element_id
                fresh.add(old_id)
        else:
            again = False
            for element_id in stays:
                shape = _shape_of(plan, element_id)
                covering = [(index, other) for index, other in shapes if _covers(other, shape)]
                area = 0.0 if shape is None else shape[1].area
                if area > 0.0 and sum(other[1].intersection(shape[1]).area for _index, other in covering) >= REPLACED_SHARE * area:
                    again = True
                    because = EditError(f"{element_id} stays because the scan shows it; the new element would stand in its place.", key=VISIBLE_KEY, params={"id": element_id})
                    for index in {index for index, _other in covering}:
                        for other in range(len(ops)):
                            if other not in out and (other == index or names[other] & names[index]):
                                leave_out(other, because)
            wanted = [_planned_shape(plan, ops[item["index"]], signatures) for item in refused if made[item["index"]] and item["code"] != FOUND_KEY]
            for index in (index for index in range(len(ops)) if deletes[index] and index not in out and ops[index].get("target") in mapping):
                shape = _shape_of(plan, mapping[ops[index]["target"]])
                if any(_covers(new, shape) for new in wanted) and not any(_covers(new, shape) for _index, new in shapes):
                    again = True
                    leave_out(index, EditError(f"{mapping[ops[index]['target']]} stays because the element that was to replace it does not apply.",
                                               key="assistant.edit.replacement_refused", params={"id": mapping[ops[index]["target"]]}))
            if not again:
                if not applied:
                    assert first is not None
                    raise first
                refused.sort(key=lambda item: item["index"])
                return proposal


def _shape_of(plan: BuildingPlan, element_id: str | None) -> tuple[str, Any, float, float] | None:
    """(kind, footprint in metres, low, high) of an element, None without a usable shape."""
    from samcloud.assistant.edits import _room_polygon
    from samcloud.assistant.visible_guard import _indoor_volume, _safe
    from shapely import affinity

    found = find_element(plan, str(element_id))
    if found is None:
        return None
    kind, element = found
    if kind == "room":
        polygon = _room_polygon(element)
        scale = 1.0 / float(plan.units_per_metre or 1.0)
        return None if polygon is None else (kind, affinity.scale(polygon, scale, scale, origin=(0, 0)), -math.inf, math.inf)
    volume = _safe(_indoor_volume, plan, kind, element)
    return None if volume is None else (kind, *volume)


def _planned_shape(plan: BuildingPlan, data: dict[str, Any], signatures: dict[str, Any]) -> tuple[str, Any, float, float] | None:
    """The shape a stored op would have given its new element, None when it does not tell."""
    from shapely import affinity
    from shapely.geometry import LineString, Point, Polygon

    params, scale = data.get("params") or {}, 1.0 / float(plan.units_per_metre or 1.0)
    try:
        if data.get("op") == "add_wall":
            return "wall", LineString([params["start"], params["end"]]).buffer(float(params["thickness_m"]) / 2.0, cap_style=2), -math.inf, math.inf
        if data.get("op") == "add_room":
            return "room", Polygon(params["outline"]).buffer(0), -math.inf, math.inf
        if data.get("op") == "add_opening":
            wall = (params.get("_refs") or {}).get(params["wall"]) or signatures[params["wall"]]
            line, half = LineString([wall["p0"], wall["p1"]]), float(params["width_m"]) / 2.0
            at = line.project(Point(params["center"])) if params.get("position_m") is None else float(params["position_m"])
            return "opening", LineString([line.interpolate(at - half), line.interpolate(at + half)]).buffer(0.1, cap_style=2), -math.inf, math.inf
        item, heights = (params["_stair"], ("from_z", "to_z")) if data.get("op") == "add_stair" else (params["_item"], ("z_min", "z_max"))
        low, high = ((float(item[name]) - float(plan.floor_z)) * scale for name in heights)
        return "furniture", affinity.scale(Polygon(item["footprint"]).buffer(0), scale, scale, origin=(0, 0)), low, high
    except (KeyError, TypeError, ValueError):
        return None


def _takes_place(plan: BuildingPlan, op: EditOp, deleted: set[str | None]) -> bool:
    """Does the added piece stand where one stands that the same edit deletes?"""
    from samcloud.bim.furniture_recon.discover import same_piece

    item = PlanFurniture.from_dict({**op.params["_item"], "id": "new"})
    return any(same_piece(item, other, float(plan.units_per_metre or 1.0)) for other in plan.furniture if other.id in deleted)


def _covers(new: tuple[str, Any, float, float] | None, kept: tuple[str, Any, float, float] | None) -> bool:
    """A new element stands in the place of ``kept``; a room only in that of a wall: furniture stands in rooms."""
    if new is None or kept is None or new[0] == "room" and kept[0] != "wall":
        return False
    shared = new[1].intersection(kept[1]).area
    return min(new[3], kept[3]) - max(new[2], kept[2]) > 0.05 and shared >= (REPLACED_SHARE * kept[1].area if new[0] == "room" else 0.5 * min(new[1].area, kept[1].area))


def reapply_edit(plan: BuildingPlan, record: dict[str, Any], *, cloud: Any | None = None,
                 backend: HistoryBackend | None = None, visible: tuple[Any, Any] | None = None) -> BuildingPlan:
    """``plan`` with one stored edit applied; targets re-resolved by signature (raises EditError when it no longer applies).
    ``visible``: see :func:`_replay_with_mapping`."""
    return _replay(plan, record, cloud=cloud, backend=backend, visible=visible).plan


# ------------------------------------------------------------------------------------------------------ indoor backend

def _save_indoor_plan(plan: BuildingPlan, path: Path) -> None:
    save_plan_model(plan, Path(path).parent)


_INDOOR_BACKEND: HistoryBackend | None = None


def indoor_backend() -> HistoryBackend:
    """Model access of the indoor plan model: ``plan_model.json`` of the level, base snapshot ``plan_model.base.json``."""
    global _INDOOR_BACKEND
    if _INDOOR_BACKEND is None:
        _INDOOR_BACKEND = HistoryBackend(
            kind="indoor", base_filename=BASE_FILENAME, model_path=plan_model_path, load=load_plan_model,
            save=_save_indoor_plan, semantic_hash=_plan_hash, file_hash=_file_hash_of, new_proposal=Proposal,
            op_from_dict=EditOp.from_dict, resolve_signature=resolve_signature, diff=diff_plans)
    return _INDOOR_BACKEND


# ------------------------------------------------------------------------------------------------- module functions

def history_locked(project: Path | str, level_id: str) -> bool:
    """Non-blocking: True while a writer holds the history lock of a level (in this process or another one)."""
    if not _THREAD_LOCK.acquire(blocking=False):
        return True
    try:
        lock = assistant_dir(project, level_id) / LOCK_FILENAME
        if not lock.is_file():
            return False
        try:
            handle = open(lock, "a+b")
        except OSError:
            return False
        with handle:
            if not _try_lock(handle):
                return True
            _unlock(handle)
            return False
    finally:
        _THREAD_LOCK.release()


def ensure_applied(project: Path | str, level_id: str, *, cloud: Any | None = None,
                   backend: HistoryBackend | None = None) -> ReapplyReport:
    """Re-apply the active edits when the pipeline recomputed ``plan_model.json``; no ``edits.json`` = touch nothing.

    Pipeline hook: call after the clean plan wrote ``plan_model.json`` (and before the IFC export reads it).
    ``backend`` is the domain's model access (default: the indoor plan model).
    """
    history = History(project, level_id, backend)
    if not history.edits_path.is_file():
        return ReapplyReport()
    return history.ensure_applied(cloud=cloud)


def edit_changes(project: Path | str, level_id: str,
                 backend: HistoryBackend | None = None) -> tuple[BuildingPlan | None, BuildingPlan | None, list[Change]]:
    """(base plan, edited plan, element changes between them) of a level with active edits, else (None, None, [])."""
    history = History.load(project, level_id, backend)
    if not history.exists() or not history.active_edits():
        return None, None, []
    base = history.base_plan()
    if base is None or not history.plan_path.is_file():
        return None, None, []
    edited = history.current_plan()
    return base, edited, history.backend.diff(base, edited)


def apply_to_result(result: Any, project: Path | str, level_id: str, language: str | None = None) -> Any:
    """DXF hook: ``result`` with the assistant's edits patched in (the same object when there is nothing to patch).

    Call in ``samcloud.dxf.jobs.run_export`` after ``apply_reconstructed_outlines``.  ``language`` is accepted for the
    hook signature; texts stay pipeline-identical (export-time translation is done elsewhere).
    """
    del language
    if not History(project, level_id).edits_path.is_file():
        return result
    ensure_applied(project, level_id)
    base, edited, changes = edit_changes(project, level_id)
    if base is None or edited is None or not changes:
        return result
    from samcloud.assistant.dxf_patch import apply_dxf_patch

    return apply_dxf_patch(result, base, edited, changes)


__all__ = ["AcceptReport", "History", "HistoryError", "ReapplyReport", "UndoReport", "apply_to_result", "close_rooms",
           "edit_changes", "ensure_applied", "history_locked", "indoor_backend", "map_ids", "reapply_edit"]
