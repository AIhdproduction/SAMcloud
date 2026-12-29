# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Collected change requests of one project level: drafts with one location and one instruction each, sent together.

``queue.json`` lies beside ``edits.json`` and is written with the same lock and the same atomic write, but it is no part
of the edit history: no export counts as outdated because of it.  A request goes through

``draft`` -> ``sending`` -> ``proposed`` | ``question`` | ``not_done`` | ``answered`` | ``failed`` | ``lost`` (its location is gone),
and a proposed one -> ``applied`` (its own edit in ``edits.json``) | ``rejected``; an applied one -> ``undone`` | ``stale``.

An edit carries the id of its request, written in the same commit, so :meth:`RequestQueue.items` can always tell what
really happened: a request that was being sent when the app stopped is a draft again, and one whose edit was already
stored is applied, never sent or applied twice.

Proposals are stored like history records (operations and element signatures) and replayed on the current model, so they
survive a restart and other edits.  :meth:`RequestQueue.view` builds the model with some of them switched off; that is
only a view, nothing on disk changes."""

from __future__ import annotations

import copy
import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable

from samcloud.app.i18n import current_language, t, translate_or
from samcloud.assistant import agent as agent_module
from samcloud.assistant import prompts
from samcloud.assistant.agent import TurnResult, run_turn
from samcloud.assistant.chat_store import ChatStore
from samcloud.assistant.domains.base import TIER_FULL
from samcloud.assistant.edits import EditError
from samcloud.assistant.history import (
    MAX_PROMPT_LENGTH,
    History,
    HistoryError,
    _atomic_write,
    _locked,
    _now,
    _read_text,
    _redact,
    _replay_with_mapping,
    _scrub,
    _sha256,
)
from samcloud.assistant.paths import assistant_dir
from samcloud.assistant.providers.base import CHARS_PER_TOKEN, estimate_tokens
from samcloud.assistant.request_batch import RULES, BatchItem, RequestBatch, findings_message, request_text, signature_of

LOGGER = logging.getLogger(__name__)

QUEUE_FILENAME = "queue.json"
QUEUE_VERSION = 1
SENDABLE = ("draft", "question", "not_done", "answered", "failed", "rejected", "undone")
EDITABLE = (*SENDABLE, "lost")
WITH_CHANGE = ("proposed", "applied")
FINISHED = ("applied", "answered", "rejected", "undone")
TOOL_RESULTS_PER_REQUEST = 2  # tool results (and photos) of one request kept free in the context window
PACKET_RESERVE_TOKENS = 1200  # room for the correction round and the answer of a packet


@dataclass
class SendState(agent_module.ActivityProgress):
    """What the page shows while requests are being sent."""

    done: int = 0
    total: int = 0
    requests_done: int = 0
    requests_total: int = 0
    active_uids: set[str] = field(default_factory=set)
    reported: dict[str, str] = field(default_factory=dict)
    handled_uids: set[str] = field(default_factory=set)
    cancel: threading.Event = field(default_factory=threading.Event)

    def begin_packet(self, uids: Iterable[str]) -> None:
        now = time.monotonic()
        with self._lock:
            self.active_uids = set(uids)
            self.reported.clear()
            self.last_activity_at = now

    def mark_reported(self, uid: str, status: str | None) -> None:
        now = time.monotonic()
        with self._lock:
            if status is None:
                self.reported.pop(uid, None)
                self.handled_uids.discard(uid)
            else:
                self.reported[uid] = status
                self.handled_uids.add(uid)
            self.requests_done = len(self.handled_uids)
            self.last_activity_at = now

    def finish_uids(self, uids: Iterable[str]) -> None:
        now = time.monotonic()
        with self._lock:
            for uid in uids:
                self.active_uids.discard(uid)
                self.handled_uids.add(uid)
            self.requests_done = len(self.handled_uids)
            self.last_activity_at = now

    def end_packet(self, finished_uids: Iterable[str]) -> None:
        now = time.monotonic()
        with self._lock:
            self.active_uids.clear()
            self.reported.clear()
            self.handled_uids.update(finished_uids)
            self.requests_done = len(self.handled_uids)
            self.last_activity_at = now

    def status_snapshot(self) -> tuple[int, int, frozenset[str], dict[str, str], bool]:
        with self._lock:
            return (
                self.requests_done,
                self.requests_total,
                frozenset(self.active_uids),
                dict(self.reported),
                self.cancel.is_set(),
            )


@dataclass
class SendReport:
    sent: int = 0
    packets: int = 0
    applied: int = 0
    left: int = 0  # requests that went back to the drafts
    cancelled: bool = False
    error: str | None = None
    error_kind: str | None = None
    cost_usd: float | None = None


@dataclass
class QueueView:
    """The level with every proposal applied except the hidden ones (nothing on disk is changed)."""

    model: Any
    stored: Any = None  # the same without the open proposals: what the drawing shows
    proposals: dict[str, Any] = field(default_factory=dict)  # proposed and visible: its change on top of the others
    hidden: set[str] = field(default_factory=set)
    follows: dict[str, int] = field(default_factory=dict)  # hidden only because it builds on this request number
    blocked: dict[str, str] = field(default_factory=dict)  # proposals that no longer fit the model, with the reason
    others: int = 0  # later changes outside the list that build on a hidden one and are left out with it
    changed_disk: bool = False  # an applied change is hidden: ``model`` differs from the drawing on disk


@dataclass
class _Turn:
    """The model the requests go to and the room its context window leaves."""

    settings: Any
    mode: str
    creds: dict[str, Any]
    provider: Any
    domain: Any
    tier: str
    price: Any
    limited: bool
    images: bool
    window: int


_SENDS: dict[tuple[str, str], SendState] = {}
_ACCEPTING: dict[tuple[str, str], threading.Lock] = {}
_GUARD = threading.Lock()


def _error(key: str, **params: Any) -> HistoryError:
    return HistoryError(t(key, **params), key=key, params=params)


def removable(item: dict[str, Any]) -> bool:
    """Finished; an answered, rejected or undone request that is ticked again waits for sending."""
    return item["status"] in FINISHED and not (item["send"] and item["status"] in SENDABLE)


def error_text(error: Exception) -> str:
    if isinstance(error, EditError):
        return translate_or(error.key, error.message, **dict(error.params or {}))
    return t("assistant.agent.unexpected", detail=type(error).__name__)


def _summary(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What the list says about a change: element, kind of change and reference of each entry."""
    return [{**{key: entry.get(key) for key in ("element_id", "kind", "change")}, "ref": next(
        (row["ref"] for row in (entry, entry.get("after") or {}, entry.get("before") or {}) if row.get("ref")), None)}
            for entry in entries]


class RequestQueue:
    """The request list of one :class:`~samcloud.assistant.service.AssistantService` (``service.queue``)."""

    def __init__(self, service: Any) -> None:
        self.service = service
        self.path = assistant_dir(service.project, service.level_id) / QUEUE_FILENAME
        self._views: dict[Any, QueueView] = {}

    # -------------------------------------------------------------------------------------------------------- storage
    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(_read_text(self.path))
        except FileNotFoundError:
            return {"version": QUEUE_VERSION, "items": []}
        except (OSError, ValueError) as error:  # never overwritten: the requests may still be rescued from the file
            raise _error("assistant.queue.unreadable") from error
        if not isinstance(data, dict) or data.get("version") != QUEUE_VERSION or not isinstance(data.get("items"), list):
            raise _error("assistant.queue.unreadable")
        for item in data["items"]:  # written by an earlier build
            item.setdefault("signature", next(iter(item.pop("signatures", None) or []), None))
            item.setdefault("looks", [])
            item.setdefault("computed", None)
        return data

    def _update(self, change: Callable[[dict[str, Any]], Any]) -> Any:
        with _locked(self.path.parent):
            data = self._read()
            result = change(data)
            _atomic_write(self.path, json.dumps(_scrub(data), indent=1, ensure_ascii=False) + "\n")
            return result

    def _change(self, uid: str, change: Callable[[dict[str, Any]], Any], allowed: Iterable[str] | None = None) -> Any:
        def apply(data: dict[str, Any]) -> Any:
            item = next((row for row in data["items"] if row["uid"] == uid), None)
            if item is None:
                raise _error("assistant.queue.unknown")
            if allowed is not None and item["status"] not in allowed:
                raise _error("assistant.queue.wrong_state", number=item["number"])
            return change(item)

        return self._update(apply)

    def _history(self) -> History:
        return self.service._history()

    def _reconcile(self, data: dict[str, Any]) -> bool:
        """Bring the statuses in line with ``edits.json`` and with what is really running; True when one changed.  The
        edits are read here, after ``data``: a list newer than the edits would take an applied change for undone."""
        history = self._history()
        latest = {str(edit["request_id"]): edit for edit in history.edits() if edit.get("request_id")}
        changed = False
        for item in data["items"]:
            before = (item["status"], item.get("edit_id"))
            edit = latest.get(item["uid"])
            status = None if edit is None else edit.get("status")
            if status in ("active", "stale"):
                item["status"], item["edit_id"] = "applied" if status == "active" else "stale", str(edit["id"])
                if status == "stale":
                    item["message"] = translate_or(str(edit.get("stale_code") or ""), str(edit.get("stale_reason") or ""))
            elif item["status"] in ("applied", "stale"):
                item.update(status="undone", send=False, edit_id=None, change=None, message="")
            elif item["status"] == "sending" and self.service._key not in _SENDS:
                item["status"] = "draft"
            changed |= before != (item["status"], item.get("edit_id"))
            if item["status"] == "applied" and not item.get("change"):
                item["change"], changed = self._restored_change(history, edit, data["items"]), True
        return changed

    def _restored_change(self, history: History, edit: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, Any]:
        """The change of an applied request from its stored edit, for a list that lost it."""
        preview: dict[str, Any] = {"added": [], "removed": [], "moved": []}
        earlier: set[str] = set()
        try:
            model = history.base_plan()
            for record in history.active_edits():
                proposal = _replay_with_mapping(model, record, backend=history.backend)[0]
                if record["id"] == edit["id"]:
                    preview = self.service._work_domain().preview(proposal)
                    break
                model = proposal.plan
                if {str(entry["element_id"]) for entry in record["changes"]} & set(edit["signatures"]):
                    earlier.add(str(record.get("request_id")))
        except Exception as error:  # noqa: BLE001 - the change is known without its outline too
            LOGGER.warning("assistant: outline of edit %s not restored (%s)", edit["id"], type(error).__name__)
        bases = [item for item in items if item["uid"] in earlier and item.get("change")]
        return {"ops": edit["ops"], "signatures": edit["signatures"], "depends": sorted(item["uid"] for item in bases),
                "confirm": False, "summary": _summary(edit["changes"]), "preview": preview, "provider": edit["provider"],
                "model": edit["model"], "checked": None,
                "seq": max((item["change"]["seq"] for item in bases), default=0) + 0.5}  # after its bases, before what follows

    def items(self) -> list[dict[str, Any]]:
        """Every request in list order, with its real state (see the module text).  Raises when the file is broken."""
        data = self._read()
        if not data["items"]:
            return []
        if self._reconcile(copy.deepcopy(data)):
            self._update(self._reconcile)
            data = self._read()
        return data["items"]

    def item(self, uid: str) -> dict[str, Any]:
        found = next((item for item in self.items() if item["uid"] == uid), None)
        if found is None:
            raise _error("assistant.queue.unknown")
        return found

    # ----------------------------------------------------------------------------------------------------- the requests
    def _place(self, selections: list[dict[str, Any]]) -> dict[str, Any]:
        """The stored form of a location: exactly one selected element, point or marking."""
        places = [sel for sel in selections or [] if isinstance(sel, dict) and sel.get("type") in ("element", "point", "missing")]
        if len(places) != 1:
            raise _error("assistant.queue.one_location" if places else "assistant.queue.no_location")
        place = copy.deepcopy(places[0])
        known: dict[str, Any] = {"signature": None, "looks": [], "computed": None}
        if place["type"] == "element":
            domain = self.service._work_domain()
            known["signature"] = signature_of(domain, domain.current_model(), str(place.get("id") or ""))
            if known["signature"] is None:
                raise _error("assistant.queue.location_lost")
            known["computed"] = self._computed()
        return {"selection": place, **known, "label": self.service.chip_label(place)}

    def _computed(self) -> str:
        """Which computation the automatic plan comes from: within one, an id always names the same element."""
        history = self._history()
        edited = history._state_hash() == _sha256(history.plan_path) and (history.active_edits() or history.stale_edits())
        base = history.base_plan() if edited else None
        return history.backend.semantic_hash(history.current_plan() if base is None else base)

    @staticmethod
    def _text(text: str) -> str:
        text = _redact(str(text or "").strip())
        if not text:
            raise _error("assistant.queue.no_text")
        if len(text) > MAX_PROMPT_LENGTH:
            raise _error("assistant.queue.text_too_long", count=MAX_PROMPT_LENGTH)
        return text

    def add(self, selections: list[dict[str, Any]], text: str) -> dict[str, Any]:
        """Store a new draft from the current location and instruction; raises with what is missing."""
        if not str(text or "").strip() and not selections:
            raise _error("assistant.queue.nothing")
        place, text = self._place(selections), self._text(text)

        def append(data: dict[str, Any]) -> dict[str, Any]:
            number = max([int(data.get("last_number") or 0), *(int(item["number"]) for item in data["items"])]) + 1
            data["last_number"] = number  # also after a deletion: old messages name requests by their number
            item = {"uid": uuid.uuid4().hex, "number": number, "created": _now(), "text": text, "send": True,
                    "status": "draft", "message": "", "allow_manual": False, "edit_id": None, "change": None, **place}
            data["items"].append(item)
            return copy.deepcopy(item)

        return self._update(append)

    def edit(self, uid: str, *, text: str | None = None, selections: list[dict[str, Any]] | None = None) -> None:
        """New instruction and / or location: the request is a draft again."""
        values = {**({} if text is None else {"text": self._text(text)}),
                  **({} if selections is None else self._place(selections))}
        if selections is None and self.item(uid)["status"] == "lost":
            raise _error("assistant.queue.location_lost")
        old = self.item(uid)["selection"]
        self._change(uid, lambda item: item.update(values, status="draft", send=True, message="", allow_manual=False, confirmed=None), EDITABLE)
        if selections is not None and old.get("id") != values["selection"].get("id"):
            self._drop_marking(old)

    def choose(self, uid: str, send: bool) -> None:
        self._change(uid, lambda item: item.update(send=bool(send)), SENDABLE)

    def confirm_place(self, uid: str) -> None:
        """The user wants the element the button names (``place``) although the point cloud shows nothing there."""
        self._change(uid, lambda item: item.update(status="draft", send=True, message="", allow_manual=True,
                                                   confirmed=item.get("place")), ("question",))

    def move(self, uid: str, step: int) -> None:
        def swap(data: dict[str, Any]) -> None:
            rows = data["items"]
            index = next((i for i, item in enumerate(rows) if item["uid"] == uid), None)
            if index is not None and 0 <= index + step < len(rows):
                rows.insert(index + step, rows.pop(index))

        self._update(swap)

    def remove(self, uid: str) -> None:
        """Take a request off the list; an applied change stays applied, an open proposal must be decided first."""
        item = self.item(uid)
        if item["status"] in ("sending", "proposed"):
            raise _error("assistant.queue.wrong_state", number=item["number"])
        self._update(lambda data: data.update(items=[row for row in data["items"] if row["uid"] != uid]))
        if item["status"] not in ("applied", "stale"):
            self._drop_marking(item["selection"])

    def remove_finished(self) -> int:
        """Take the applied, answered, rejected and undone requests off the list; the stored edits stay as they are."""
        self.items()  # the statuses as they are now
        gone: list[dict[str, Any]] = []

        def drop(data: dict[str, Any]) -> None:
            gone.extend(item for item in data["items"] if removable(item))
            data["items"] = [item for item in data["items"] if item not in gone]

        self._update(drop)
        for item in gone:
            if item["status"] != "applied":
                self._drop_marking(item["selection"])
        return len(gone)

    def _drop_marking(self, selection: dict[str, Any]) -> None:
        if selection.get("type") == "missing" and selection.get("id"):
            self.service.remove_marking(str(selection["id"]))

    def marking_ids(self) -> set[str]:
        """Markings that belong to a request (they are not offered as the location of a new question)."""
        try:
            return {str(item["selection"].get("id")) for item in self._read()["items"]
                    if item["selection"].get("type") == "missing"}
        except HistoryError:
            return set()

    # ------------------------------------------------------------------------------------------------------- locations
    def _locate(self, item: dict[str, Any], domain: Any, model: Any) -> dict[str, Any] | None:
        """The request's location in ``model``; None when the element is gone, different or no longer clear."""
        selection = item["selection"]
        if selection.get("type") != "element":
            return dict(selection)
        backend, own = domain.history_backend(), str(selection["id"])
        rows, history = {row["uid"]: row["status"] for row in self._read()["items"]}, self._history()
        valid = [look["signature"] for look in item["looks"]  # not of a rejected, failed or undone change
                 if rows.get(look["by"]) in WITH_CHANGE or history.live_request_edit(look["by"]) is not None]
        others: set[str | None] = set()
        for signature in (*valid, item["signature"]):
            try:
                found = backend.resolve_signature(model, signature, preferred_id=own, strict=True)
            except EditError:  # matches several
                found = None
                others.add(None)
            if found == own:
                return domain.refresh_selection(dict(selection), model)
            if found is not None:
                others.add(found)
        other = others.pop() if len(others) == 1 else None
        if other is None or item["computed"] in (None, self._computed()):  # another element, not a new id of this one
            return None
        return domain.refresh_selection({**selection, "id": other}, model)

    def spots(self, view: QueueView, items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """{uid: {"bounds" (metres), "z", "global_id", "marking"}} of the locations as they are now, for the numbers in
        the views and "go to"; without the ones that are gone.  A change that removed its own element stays there."""
        domain = self.service._work_domain()
        spots = {}
        for item in items:
            place = self._locate(item, domain, view.model)
            rings: list[Any] = []
            if place is not None and place["type"] == "element":
                rings = [ring for ring in domain.outline(place, view.model) if ring]
            elif place is not None:
                rings = [place.get("ring") or [[place["x"], place["y"]]]]
            if not rings and item["status"] in WITH_CHANGE and item.get("change"):
                for entry in [entry for bucket in item["change"]["preview"].values() for entry in bucket]:
                    shape = entry.get("before") or entry.get("after") or []
                    rings.extend(shape if shape and isinstance(shape[0][0], (list, tuple)) else [shape])
            points = [point for ring in rings for point in ring]
            if not points:
                continue
            xs, ys = [float(point[0]) for point in points], [float(point[1]) for point in points]
            known = place is not None and place["type"] == "element"
            place = place or {"id": item["selection"].get("id")}
            spots[item["uid"]] = {
                "bounds": [min(xs), min(ys), max(xs), max(ys)], "z": float(place.get("z") or 0.0),
                "global_id": next(iter(self.service.global_ids_for([place])), "") if known else "",
                "marking": place.get("type") == "missing"}
        return spots

    # ------------------------------------------------------------------------------------------------------------ view
    def stamp(self) -> tuple[Any, ...]:
        """Changes whenever the list, the edits or the plan file change."""
        history = self._history()
        stamps = []
        for path in (self.path, history.edits_path, history.plan_path):
            try:
                stat = path.stat()
                stamps.append((stat.st_mtime_ns, stat.st_size))
            except OSError:
                stamps.append(None)
        return tuple(stamps)

    def view(self, hidden: Iterable[str] = ()) -> QueueView:
        """The level without the changes of ``hidden`` (and of the requests that build on them), all others applied."""
        wanted = frozenset(hidden)
        cached_as = (self.stamp(), wanted)
        if cached_as not in self._views:
            items = self.items()
            cached_as = (self.stamp(), wanted)
            self._views = {**{k: v for k, v in list(self._views.items())[-3:] if k[0] == cached_as[0]},
                           cached_as: self._compose(items, wanted)}
        return self._views[cached_as]

    def _compose(self, items: list[dict[str, Any]], wanted: frozenset[str]) -> QueueView:
        backend = self.service._backend()
        history = self._history()
        by_uid = {item["uid"]: item for item in items}
        changes = sorted((item for item in items if item["status"] in WITH_CHANGE and item.get("change")),
                         key=lambda item: item["change"]["seq"])
        view = QueueView(None)
        for item in changes:
            uid = item["uid"]
            base = next((dep for dep in item["change"]["depends"] if dep in view.hidden), None)
            if uid in wanted or base is not None:
                view.hidden.add(uid)
                if uid not in wanted:
                    view.follows[uid] = int(by_uid[base]["number"])
        if any(by_uid[uid]["status"] == "applied" for uid in view.hidden):
            view.changed_disk = True
            view.model = history.base_plan()
            if view.model is None:
                raise HistoryError("The base plan snapshot is missing.", key="assistant.history.no_base")
            skipped = 0
            for record in history.active_edits():
                uid = str(record.get("request_id") or "")
                if uid in view.hidden:
                    skipped = skipped or int(by_uid[uid]["number"])
                    continue
                try:
                    view.model = _replay_with_mapping(view.model, record, backend=backend)[0].plan
                except EditError:  # built on a hidden change: never shown half
                    if uid in by_uid:
                        view.hidden.add(uid)
                        view.follows[uid] = skipped
                    else:
                        view.others += 1
        else:
            view.model = history.current_plan()
        view.stored = view.model
        for item in changes:
            uid, change = item["uid"], item["change"]
            if item["status"] != "proposed" or uid in view.hidden:
                continue
            lost = next((by_uid[dep] for dep in change["depends"] if dep in by_uid
                         and (by_uid[dep]["status"] not in WITH_CHANGE or dep in view.blocked)), None)
            if lost is not None:
                view.blocked[uid] = t("assistant.queue.builds_on_gone", number=lost["number"])
                continue
            if any(dep in view.hidden for dep in change["depends"]):
                view.hidden.add(uid)
                view.follows[uid] = next(int(by_uid[dep]["number"]) for dep in change["depends"] if dep in view.hidden)
                continue
            try:
                proposal = _replay_with_mapping(view.model, change, backend=backend)[0]
            except EditError as error:
                if view.hidden:  # it stands only with the hidden change
                    view.follows[uid] = int(by_uid[next(iter(view.hidden))]["number"])
                    view.hidden.add(uid)
                else:
                    view.blocked[uid] = error_text(error)
                continue
            view.proposals[uid] = proposal
            view.model = proposal.plan
        return view

    def marks(self, view: QueueView, items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        """Viewer colours of the visible changes in the shape of ``AssistantService.preview`` (each with ``request``),
        plus ``without``: what the view has to draw instead of the elements on disk while an applied change is hidden."""
        domain = self.service._work_domain()
        marks: dict[str, list[dict[str, Any]]] = {"added": [], "removed": [], "moved": [], "without": []}
        for item in items:
            uid = item["uid"]
            if uid in view.proposals:
                preview = domain.preview(view.proposals[uid])
            elif item["status"] == "applied" and uid not in view.hidden and item.get("change"):
                preview = item["change"]["preview"]
            else:
                continue
            for bucket in ("added", "removed", "moved"):
                marks[bucket].extend({**entry, "request": item["number"]} for entry in preview.get(bucket) or [])
        if view.changed_disk:
            history = self._history()
            current = history.current_plan()  # the open proposals have their own colours: compared without them
            entries = [change.to_dict() for change in history.backend.diff(current, view.stored)]
            preview = domain.preview(SimpleNamespace(base=current, plan=view.stored, summary=lambda: entries))
            marks["without"] = [entry for bucket in preview.values() for entry in bucket]
        return marks

    # ----------------------------------------------------------------------------------------------------- packing
    def _turn(self) -> _Turn:
        from samcloud.assistant.costs import UNLIMITED_PROVIDERS, price_for
        from samcloud.assistant.domains.registry import resolve_tier
        from samcloud.assistant.providers.base import ModelInfo
        from samcloud.assistant.settings import images_allowed, photos_wanted

        settings, mode, creds = self.service._turn_settings()
        domain = self.service._work_domain()
        provider = agent_module.get_provider(settings.provider, settings, creds)
        model = str(settings.model or "").strip() or str(getattr(settings, "other_model", "") or "")
        info = provider.model_info(model)
        if not isinstance(info, ModelInfo):
            info = ModelInfo(id=model)
        return _Turn(settings, mode, creds, provider, domain, resolve_tier(domain, settings), price_for(info, settings),
                     settings.provider not in UNLIMITED_PROVIDERS and float(settings.cost_limit_request_usd or 0) > 0,
                     bool(images_allowed(settings, info.supports_images) and photos_wanted(settings, "chat_photos")),
                     agent_module.context_window(provider, info, settings))

    def _prompt_item(self, item: dict[str, Any], selection: dict[str, Any]) -> BatchItem:
        return BatchItem(int(item["number"]), item["text"], self.service.chip_label(selection), selection,
                         bool(item.get("allow_manual")), item.get("confirmed") if item.get("allow_manual") else None)

    def _request_text(self, item: BatchItem) -> str:
        """One request for the prompt, its instruction right beside its location."""
        selection = item.selection
        if item.marking:
            from samcloud.assistant.markings import prompt_block

            offset = self.service.view_frame().get("origin_offset")
            place = prompt_block([item.marking], offset or [0.0, 0.0, 0.0], offset is not None, item.allow_manual)
        else:
            shown = {key: value for key, value in selection.items() if key in ("type", "kind", "id", "x", "y", "z")}
            place = f"{item.label} {json.dumps(shown, ensure_ascii=False)}"
            if item.allow_manual:
                place += ("\nThe user confirmed this request although the point cloud shows nothing there: use manual=true "
                          "where the tool has this parameter.")
        if item.confirmed:
            place += (f"\nThe user confirmed exactly this object: {json.dumps(item.confirmed['names'], ensure_ascii=False)} "
                      f"with {item.confirmed['tool']}.")
        return request_text(item, place)

    def _packets(self, turn: _Turn, items: list[BatchItem], model: Any) -> tuple[list[list[BatchItem]], list[BatchItem]]:
        """(packets, requests too large on their own): as many requests per packet as fit the model's context window,
        its tool-call limit and the cost limit of one request."""
        from samcloud.assistant.costs import estimate_request_cost
        from samcloud.assistant.review_budget import IMAGE_TOKENS, TOOL_RESULT_TOKENS
        from samcloud.assistant.tools import tool_defs

        if not items:
            return [], []
        language = current_language()
        system = f"{prompts.system_prompt(language, vocabulary=turn.domain.vocabulary(language), tier=turn.tier)}\n\n{RULES}"
        tools, _extra = agent_module.turn_tools(turn.domain, turn.tier, images_allowed=turn.images, review=False, window=turn.window, project=self.service.project)
        edit_names = {tool.name for tool in tool_defs(turn.domain, turn.tier) if tool.is_edit}
        batch = RequestBatch(items)
        tools = batch.tools([*tools, *batch.own_type_tools(turn.domain, turn.tier)], edit_names)
        context = turn.domain.context_message(model, [], language, max_elements=agent_module.FRESH_ELEMENT_CAP)
        plain = len(turn.domain.context_message(model, [], language, max_elements=0))
        output = int(getattr(turn.settings, "max_output_tokens", 4096) or 4096)
        plan = agent_module.review_context_plan(system, tools, context, turn.window, output)
        room = plan["room"] - PACKET_RESERVE_TOKENS
        fixed = plan["system"] + plan["tools"] + plan["prompt"]
        reserve = TOOL_RESULTS_PER_REQUEST * (TOOL_RESULT_TOKENS + (IMAGE_TOKENS if turn.images else 0))
        most = self._most_requests(turn.settings)
        packets: list[list[BatchItem]] = []
        too_large: list[BatchItem] = []
        used = 0
        for item in items:
            selected = [item.selection] if item.selection.get("type") == "element" else []
            chars = len(self._request_text(item)) + max(
                0, len(turn.domain.context_message(model, selected, language, max_elements=0)) - plain)
            need = estimate_tokens(chars) + reserve
            if need > room:
                too_large.append(item)
                continue
            full = not packets or used + need > room or len(packets[-1]) >= most
            if not full and turn.limited:
                cost = estimate_request_cost(int((fixed + used + need) * CHARS_PER_TOKEN), plan["max_output"], turn.price)
                full = cost is not None and cost > float(turn.settings.cost_limit_request_usd)
            if full:
                packets.append([])
                used = 0
            packets[-1].append(item)
            used += need
        return packets, too_large

    @staticmethod
    def _tool_calls(settings: Any, count: int) -> int:
        from samcloud.assistant.tool_budget import ABSOLUTE_MAX_CALLS

        single = max(1, int(getattr(settings, "max_tool_calls", 20) or 20))
        return max(single, min(ABSOLUTE_MAX_CALLS, single + agent_module.REQUEST_CALLS_PER_ITEM * max(0, count - 1)))

    def _most_requests(self, settings: Any) -> int:
        """The largest packet whose requests all get their share of tool calls."""
        from samcloud.assistant.tool_budget import ABSOLUTE_MAX_CALLS

        single = max(1, int(getattr(settings, "max_tool_calls", 20) or 20))
        step = agent_module.REQUEST_CALLS_PER_ITEM
        return max(1, 1 + (ABSOLUTE_MAX_CALLS - single) // step, single // (2 * step))

    def packet_count(self) -> tuple[int, int]:
        """(chosen requests, packets they need) before sending; asks the provider for the model's context window."""
        view = self.view()
        chosen, _lost = self._chosen(self.items(), view)
        packets, too_large = self._packets(self._turn(), chosen, view.model) if chosen else ([], [])
        return len(chosen), len(packets) + len(too_large)

    def _chosen(self, items: list[dict[str, Any]], view: QueueView,
                uids: Iterable[str] | None = None) -> tuple[list[BatchItem], list[str]]:
        """(requests to send with their location as it is now, uids whose location is gone)."""
        domain = self.service._work_domain()
        chosen, lost = [], []
        for item in items:
            if (item["uid"] not in uids) if uids is not None else not (item["send"] and item["status"] in SENDABLE):
                continue
            selection = self._locate(item, domain, view.model)
            if selection is None:
                lost.append(item["uid"])
            else:
                chosen.append(self._prompt_item(item, selection))
        return chosen, lost

    # ------------------------------------------------------------------------------------------------------- sending
    @property
    def sending(self) -> SendState | None:
        return _SENDS.get(self.service._key)

    def cancel(self) -> None:
        """Stop after the packet that is running; the requests that were not sent stay in the list."""
        state = self.sending
        if state is not None:
            state.cancel.set()

    def send(self) -> SendReport:
        """Send every chosen request, packet after packet (blocking).  Never raises for provider or limit problems."""
        report = SendReport()
        available, reason = self.service.is_available()
        if not available:
            report.error, report.error_kind = t(reason or "assistant.agent.not_configured"), "unavailable"
            return report
        lock = self.service._ask_lock()
        if not lock.acquire(blocking=False):
            report.error, report.error_kind = t("assistant.agent.busy"), "busy"
            return report
        state = SendState()
        try:
            self.items()  # what an earlier run left behind is settled before this run counts as running
            with _GUARD:
                _SENDS[self.service._key] = state
            self._send(state, report)
        except Exception as error:  # noqa: BLE001 - the drafts stay, the page shows why
            LOGGER.warning("assistant: sending requests stopped (%s)", type(error).__name__)
            report.error = str(error) if hasattr(error, "kind") else error_text(error)
            report.error_kind = str(getattr(error, "kind", "") or "error")
        finally:
            with _GUARD:
                _SENDS.pop(self.service._key, None)
            try:
                self.items()  # whatever is still "sending" is a draft again
            except (HistoryError, OSError):
                LOGGER.warning("assistant: request list could not be updated after sending")
            lock.release()
        return report

    def _send(self, state: SendState, report: SendReport) -> None:
        self.service._reapply_edits(self.service._work_domain())
        turn = self._turn()
        by_number: dict[int, str] = {}

        def start(data: dict[str, Any]) -> None:
            for item in data["items"]:
                if item["send"] and item["status"] in SENDABLE:
                    item.update(status="sending", message="", change=None)
                    by_number[int(item["number"])] = item["uid"]

        self._update(start)
        waiting = set(by_number.values())
        view = self.view()
        chosen, lost = self._chosen(self.items(), view, waiting)
        packets, too_large = self._packets(turn, chosen, view.model)
        work = [[by_number[item.number] for item in packet] for packet in packets]
        state.requests_total = sum(len(packet) for packet in work)
        state.touch()
        self._finish({uid: ("lost", t("assistant.queue.location_lost")) for uid in lost})
        self._finish({by_number[item.number]: ("failed", t("assistant.queue.too_large")) for item in too_large})
        while work:
            state.total = state.done + len(work)
            if state.cancel.is_set():
                report.cancelled = True
                break
            packet = work.pop(0)
            state.begin_packet(packet)
            split = self._send_packet(turn, packet, report)
            if report.error:
                break
            work[:0] = split
            if not split:
                state.done += 1
        report.left = sum(item["status"] == "sending" for item in self.items())

    def _finish(self, results: dict[str, tuple[str, str]]) -> None:
        if not results:
            return

        def store(data: dict[str, Any]) -> None:
            for item in data["items"]:
                if item["uid"] in results:
                    status, message = results[item["uid"]]
                    item.update(status=status, message=message, send=False)

        self._update(store)

    def _send_packet(self, turn: _Turn, uids: list[str], report: SendReport) -> list[list[str]]:
        """One packet: ask, store what came back, apply it when the mode says so.  Returns the smaller packets to send
        instead when the model had no room for this one; ``report.error`` stops the run."""
        state = self.sending
        items = self.items()
        by_uid = {item["uid"]: item for item in items}
        view = self.view()  # with every open proposal, so this packet builds on the ones before it
        chosen, lost = self._chosen(items, view, uids)
        self._finish({uid: ("lost", t("assistant.queue.location_lost")) for uid in lost})
        if state is not None and lost:
            state.finish_uids(lost)
        if not chosen:
            return []
        uid_of = {int(item["number"]): item["uid"] for item in items}

        def on_report(number: int, reported_status: str | None) -> None:
            if state is not None and number in uid_of:
                state.mark_reported(uid_of[number], reported_status)

        batch = RequestBatch(chosen, on_report=on_report if state is not None else None)
        settings = copy.copy(turn.settings)
        if getattr(turn.provider, "agentic", False):  # one session works through the whole packet
            total_calls = self._tool_calls(settings, len(chosen))
            settings.agent_timeout_s = float(settings.request_timeout_s or 120.0) * agent_module.AGENT_TIMEOUT_FACTOR * (
                total_calls / max(1, int(turn.settings.max_tool_calls or 20)))
        result = run_turn(
            project=self.service.project, level_id=self.service.level_id,
            prompt="\n\n".join(self._request_text(item) for item in chosen),
            selection=[item.selection for item in chosen if item.selection.get("type") == "element"],
            settings=settings, creds=turn.creds, provider=turn.provider, plan=view.model, domain=turn.domain, tier=turn.tier,
            markings=[item.marking for item in chosen if item.marking], system_extra=RULES, requests=batch,
            progress=state,
        )
        report.packets += 1
        if result.cost_usd is not None:
            report.cost_usd = (report.cost_usd or 0.0) + result.cost_usd
        if result.error is not None:
            batch.settle(only_reported=True)  # finished requests are kept, the others are sent again or stay drafts
        still_open = [uid_of[item.number] for item in chosen if item.outcome == "open"]
        settled = [uid_of[item.number] for item in chosen if item.outcome != "open"]
        self._store(batch, view, uid_of, result, turn.domain)
        report.sent += len(chosen) - len(still_open)
        findings_by_uid = {uid_of[item.number]: list(item.findings) for item in chosen if item.outcome == "proposed" and item.findings}
        notes_by_uid = {uid_of[item.number]: item.message for item in chosen if item.outcome == "proposed" and item.message}
        self._apply_by_mode(
            turn,
            [uid_of[item.number] for item in chosen if item.outcome == "proposed" and item.reported],
            report,
            findings_by_uid=findings_by_uid,
            notes_by_uid=notes_by_uid,
        )
        self._log(chosen, result)
        self._follow(batch, view, turn.domain)
        if result.error is None or not still_open:
            if state is not None:
                state.end_packet(settled)
            return []
        if result.error_kind == "output_limit":  # not a question of size: fewer requests would not help, the next packet may
            self._finish({uid: ("failed", result.error) for uid in still_open})
            if state is not None:
                state.end_packet([*settled, *still_open])
            return []
        if result.error_kind not in ("context", "too_many_tools"):
            report.error, report.error_kind = result.error, result.error_kind
            if state is not None:
                state.end_packet(settled)
            return []
        if len(chosen) == 1:
            self._finish({still_open[0]: ("failed", t("assistant.queue.too_large") if result.error_kind == "context"
                                          else result.error)})
            if state is not None:
                state.end_packet([*settled, *still_open])
            return []
        if state is not None:
            state.end_packet(settled)
        LOGGER.info("assistant: packet of %d requests split (%s)", len(chosen), result.error_kind)
        middle = (len(still_open) + 1) // 2
        return [part for part in (still_open[:middle], still_open[middle:]) if part]

    def _store(self, batch: RequestBatch, view: QueueView, uid_of: dict[int, str], result: TurnResult, domain: Any) -> None:
        """Write the outcome of a packet in one go; earlier proposals are not touched."""
        rows = {uid_of[item.number]: item for item in batch.items.values() if item.outcome != "open"}
        changes = {}
        for uid, item in rows.items():
            if item.outcome == "proposed":
                proposal = item.proposal
                changes[uid] = {
                    "ops": [op.to_dict() for op in proposal.ops], "signatures": copy.deepcopy(proposal.signatures),
                    "depends": self._depends(item, view, uid_of), "confirm": bool(proposal.needs_confirmation()),
                    "summary": _summary(proposal.summary()), "reason": _redact(item.reason),
                    "preview": domain.preview(proposal), "provider": result.provider, "model": result.model,
                    "checked": domain.history_backend().semantic_hash(proposal.base),
                }
        places = {uid_of[item.number]: item.selection for item in batch.items.values()}

        def store(data: dict[str, Any]) -> None:
            seq = max((int((item.get("change") or {}).get("seq") or 0) for item in data["items"]), default=0)
            for item in sorted(data["items"], key=lambda row: rows[row["uid"]].position if row["uid"] in rows else -1):
                uid = item["uid"]
                if uid not in rows:
                    continue
                outcome = rows[uid]
                message = outcome.message
                if outcome.outcome == "proposed" and not outcome.reported and outcome.report != "done" and outcome.qa_attempts == 0:
                    not_confirmed = t("assistant.queue.not_confirmed")
                    message = f"{not_confirmed}\n{message}".strip() if message else not_confirmed
                if outcome.outcome == "proposed" and outcome.findings:
                    note = findings_message(outcome.findings)
                    message = f"{message}\n{note}".strip() if message else note
                manual = bool(outcome.refused and outcome.outcome == "question")
                item.update(status=outcome.outcome, message=_redact(message), send=False, change=None, manual=manual,
                            place=outcome.wish if manual else None, selection=places[uid])
                if outcome.outcome == "question":  # a new question: what was confirmed before does not answer it
                    item.update(allow_manual=False, confirmed=None)
                if uid in changes:
                    seq += 1
                    item["change"] = {**changes[uid], "seq": seq}

        self._update(store)

    def _depends(self, item: BatchItem, view: QueueView, uid_of: dict[int, str]) -> list[str]:
        """The requests this change builds on: in its own packet, and every earlier open or applied one that made or
        changed an element it uses."""
        used = set(item.proposal.signatures)
        depends = {uid_of[number] for number in item.builds_on if number in uid_of}
        for row in self.items():
            if row["status"] in WITH_CHANGE and row.get("change") and row["uid"] not in depends:
                proposal = view.proposals.get(row["uid"])
                changed = proposal.changed_ids() if proposal is not None else {
                    str(entry["element_id"]) for entry in row["change"]["summary"]}
                if used & changed:
                    depends.add(row["uid"])
        return sorted(depends)

    def _follow(self, batch: RequestBatch, view: QueueView, domain: Any) -> None:
        """A request may point at an element this packet changed: remember how the same element looks after each change of
        the packet, so it is found again whichever of them are accepted.  Also for the requests of the packet itself: a
        rejected one is sent again.  A new element that got the old id is not the same element."""
        uids = {int(item["number"]): item["uid"] for item in self.items()}
        steps = [(uids.get(item.number), item.proposal) for item in sorted(batch.items.values(), key=lambda item: item.position)
                 if item.proposal is not None]
        created = {element for _uid, proposal in steps for element in proposal.created}
        additions: dict[str, list[dict[str, Any]]] = {}
        for item in self.items():
            before = self._locate(item, domain, view.model) if item["selection"].get("type") == "element" else None
            if before is None or before["id"] in created:
                continue
            last = signature_of(domain, view.model, before["id"])
            for uid, proposal in steps:
                look = signature_of(domain, proposal.plan, before["id"])
                if look is not None and look != last:
                    additions.setdefault(item["uid"], []).append({"by": uid, "signature": look})
                last = look
        sent = {uids.get(number) for number in batch.items}

        def store(data: dict[str, Any]) -> None:
            for item in data["items"]:  # what a request sent again proposed before does not count any more
                item["looks"] = [*(look for look in item["looks"] if look["by"] not in sent), *additions.get(item["uid"], [])]

        self._update(store)

    def _log(self, items: list[BatchItem], result: TurnResult) -> None:
        """The packet in the chat history of the level, like a normal question and its answer."""
        store = ChatStore(self.service.project, self.service.level_id)
        store.append("user", "\n".join(f"{item.number}. {item.text}" for item in items),
                     {"selection": [item.label for item in items], "provider": result.provider, "model": result.model})
        rows = {int(row["number"]): row for row in self.items()}  # as stored now: an applied change is no proposal any more
        lines = []
        for number in (item.number for item in items if item.number in rows):
            row = rows[number]
            note = row["message"] or (row.get("change") or {}).get("reason")
            lines.append(f"{number}. {t('assistant.queue.status.' + ('draft' if row['status'] == 'sending' else row['status']))}"
                         + (f": {note}" if note else ""))
        store.append("assistant", "\n".join([*([result.error] if result.error else []), *lines]), {
            "tools": result.tool_log, "cost_usd": result.cost_usd, "provider": result.provider, "model": result.model,
            "input_tokens": result.usage.input_tokens, "output_tokens": result.usage.output_tokens,
            "error_kind": result.error_kind, "changes": sum(item.outcome == "proposed" for item in items)})

    def _apply_by_mode(
        self,
        turn: _Turn,
        uids: list[str],
        report: SendReport,
        *,
        findings_by_uid: dict[str, list[dict[str, Any]]] | None = None,
        notes_by_uid: dict[str, str] | None = None,
    ) -> None:
        """Direct and automatic mode: each finished request is applied on its own.  Removals and large changes, and what
        builds on them, wait for the user."""
        direct = turn.mode == "yes" or (not turn.mode and turn.tier == TIER_FULL)
        if not direct and turn.mode != "auto":
            return
        for uid in uids:
            verdict = None
            remaining = (findings_by_uid or {}).get(uid) or []
            partial = (notes_by_uid or {}).get(uid) or ""
            findings_note = findings_message(remaining)
            note_tail = f"{partial}\n{findings_note}".strip() if (partial and findings_note) else (partial or findings_note)
            try:
                if not direct:
                    from samcloud.assistant import auto_apply

                    proposal, _item = self._proposal(uid)
                    kind = str(getattr(turn.domain, "kind", "") or "indoor")
                    verdict = auto_apply.decide(self.service.project, self.service.level_id, kind, proposal)
                    if not verdict.apply:
                        def _keep_reason(item: dict[str, Any], note: Any = verdict, tail: str = note_tail) -> None:
                            text = str(note.to_dict().get("text") or "")
                            item["message"] = f"{text}\n{tail}".strip() if (text and tail) else (text or tail)

                        self._change(uid, _keep_reason)
                        continue
                edit_id = self.accept(uid)
                if note_tail:
                    self._change(uid, lambda item, tail=note_tail: item.update(message=tail))
                report.applied += 1
                if verdict is not None:
                    verdict.applied, verdict.edit_id = True, edit_id
                    self._history().annotate(edit_id, auto=verdict.to_dict())
            except (EditError, OSError, ValueError) as error:
                if getattr(error, "key", "") != "assistant.agent.confirm_required":
                    self._note(uid, error_text(error))

    # --------------------------------------------------------------------------------------------------------- decide
    def _note(self, uid: str, message: str) -> None:
        self._change(uid, lambda item: item.update(message=message))

    def _proposal(self, uid: str) -> tuple[Any, dict[str, Any]]:
        """The request's change replayed on the plan on disk, checked again when that plan is not the one it was
        checked on.  Raises when it builds on an undecided request or does not fit any more."""
        items = self.items()
        by_uid = {item["uid"]: item for item in items}
        item = by_uid.get(uid)
        if item is None:
            raise _error("assistant.queue.unknown")
        if item["status"] != "proposed" or not item.get("change"):
            raise _error("assistant.queue.wrong_state", number=item["number"])
        for dep in item["change"]["depends"]:
            if dep in by_uid and by_uid[dep]["status"] != "applied":
                key = "builds_on" if by_uid[dep]["status"] == "proposed" else "builds_on_gone"
                raise _error(f"assistant.queue.{key}", number=by_uid[dep]["number"])
        domain = self.service._work_domain()
        backend = domain.history_backend()
        current = self._history().current_plan()
        proposal, mapping = _replay_with_mapping(current, item["change"], backend=backend)
        for old in item["change"]["signatures"]:  # also the elements an op only names (a host wall)
            new = mapping.get(old)
            signature = None if new is None or new in proposal.signatures else signature_of(domain, current, new)
            if signature is not None:
                proposal.signatures[new] = signature
        if backend.semantic_hash(current) != item["change"].get("checked"):
            check = agent_module._domain_qa(domain, proposal, current, self.path.parent / agent_module.QA_DIRNAME)
            if not check.ok:
                raise HistoryError(prompts.format_findings(check.new_findings), key="assistant.queue.qa_failed",
                                   params={"findings": prompts.format_findings(check.new_findings)})
        return proposal, item

    def accept(self, uid: str, *, confirmed: bool = False) -> str:
        """Store one proposed change as its own edit; returns the edit id.  A second call for the same request finds the
        stored edit and changes nothing."""
        with _GUARD:
            lock = _ACCEPTING.setdefault(self.service._key, threading.Lock())
        with lock:
            item = self.item(uid)
            if item["status"] == "applied":
                return str(item["edit_id"])
            proposal, item = self._proposal(uid)
            if proposal.needs_confirmation() and not confirmed:
                raise _error("assistant.agent.confirm_required", count=len(proposal.summary()))
            change = item["change"]
            domain = self.service._work_domain()
            report = self._history().accept_with_report(proposal, prompt=item["text"], provider=change["provider"],
                                                        model=change["model"], request_id=uid)
            preview = domain.preview(proposal)

            def store(row: dict[str, Any]) -> None:
                row.update(status="applied", edit_id=report.edit_id, message="")
                row["change"]["preview"] = preview

            self._change(uid, store)
        self.service._learn(item["text"], proposal)
        return str(report.edit_id)

    def open_proposals(self) -> list[dict[str, Any]]:
        """The proposals that wait for a decision, each after the ones it builds on."""
        found = [item for item in self.items() if item["status"] == "proposed" and item.get("change")]
        return sorted(found, key=lambda item: item["change"]["seq"])

    def accept_all(self, uids: Iterable[str] | None = None, *, confirmed: Iterable[str] = ()) -> tuple[list[str], dict[int, str]]:
        """Accept every open proposal (``uids``: only those the user saw) as its own edit; returns (edit ids, {request
        number: reason} of the ones that stay open).  ``confirmed``: the ones whose removal or large change the user
        confirmed."""
        seen, sure = None if uids is None else set(uids), set(confirmed)
        applied: list[str] = []
        failed: dict[int, str] = {}
        for item in self.open_proposals():
            if seen is not None and item["uid"] not in seen:
                failed[int(item["number"])] = t("assistant.queue.arrived_later")
                continue
            try:
                applied.append(self.accept(item["uid"], confirmed=item["uid"] in sure))
            except (EditError, OSError, ValueError) as error:
                failed[int(item["number"])] = error_text(error)
                if self.item(item["uid"])["status"] == "proposed":
                    self._note(item["uid"], error_text(error))
        return applied, failed

    def reject(self, uid: str) -> list[int]:
        """Drop one proposal; returns the numbers of the proposals that built on it (they have to be sent again)."""
        rejected = self.item(uid)
        dropped: list[int] = []

        def store(data: dict[str, Any]) -> None:
            gone = {uid}
            for item in sorted(data["items"], key=lambda row: int((row.get("change") or {}).get("seq") or 0)):
                if item["uid"] == uid:
                    if item["status"] != "proposed":
                        raise _error("assistant.queue.wrong_state", number=item["number"])
                    item.update(status="rejected", change=None, message="")
                elif item["status"] == "proposed" and gone & set(item["change"]["depends"]):
                    gone.add(item["uid"])
                    dropped.append(int(item["number"]))
                    item.update(status="failed", change=None, message=t("assistant.queue.builds_on_gone", number=rejected["number"]))

        self._update(store)
        return dropped

    def undo(self, uid: str) -> dict[str, Any]:
        """Undo the stored edit of one request (the other edits are applied again)."""
        item = self.item(uid)
        if item["status"] not in ("applied", "stale"):
            raise _error("assistant.queue.wrong_state", number=item["number"])
        report = self.service.undo(str(item["edit_id"]))
        self.items()
        return report


__all__ = ["EDITABLE", "FINISHED", "SENDABLE", "WITH_CHANGE", "QueueView", "RequestQueue", "SendReport", "SendState", "error_text", "removable"]
