# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The list of collected change requests in the AI assistant card: collect, send together, compare, decide.

One :class:`QueueBox` belongs to one :class:`~samcloud.app.components.assistant_panel.AssistantPanel`; the requests
themselves live in :class:`~samcloud.assistant.request_queue.RequestQueue`.  Slow work (the model with some changes
switched off, the number of packets, sending, accepting) runs in a worker thread; the panel draws the result with the
overlays it already has (``marks``, ``numbers``, ``markings``, ``without``).

The eye only decides what the views show.  Which changes are switched off is kept per level in memory (``_HIDDEN``), so
the DXF and the IFC view agree; it is never written to the project."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

from nicegui import background_tasks, run, ui

from samcloud.app.i18n import current_language, t

LOGGER = logging.getLogger(__name__)

NUMBER_COLORS = {"proposed": "#ffb74d", "applied": "#4bc692", "lost": "#ef6b73", "failed": "#ef6b73"}
BADGES = {"proposed": "is-modified", "applied": "is-added", "answered": "is-added", "question": "is-modified", "not_done": "is-modified",
          "failed": "is-removed", "lost": "is-removed", "stale": "is-stale"}
POLL_S = 1.0
STALE_AFTER_S = 60.0
_HIDDEN: dict[tuple[str, str], set[str]] = {}
_FOCUS_JS = """setTimeout(() => document.querySelector('[data-sam-focus="%s"]')?.focus(), 60)"""


def _format_clock(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _format_age(seconds: float) -> str:
    total = max(1, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours} h {minutes} min" if minutes else f"{hours} h"
    if minutes:
        return f"{minutes} min {secs} s" if secs else f"{minutes} min"
    return f"{secs} s"


def activity_line(progress: Any, *, now: float | None = None) -> str:
    """One live line: elapsed time, current step in plain words, step count, and stale sign-of-life notice."""
    current = time.monotonic() if now is None else float(now)
    if progress is None:
        return t(
            "assistant.progress.line",
            elapsed=_format_clock(0.0),
            step=t("assistant.progress.step.waiting"),
            steps=t("assistant.progress.steps", count=0),
        )
    started_at, last_activity_at, steps, step_key = progress.snapshot()
    elapsed = _format_clock(current - started_at)
    step = t(f"assistant.progress.step.{step_key or 'waiting'}")
    steps_text = t("assistant.progress.steps_one" if steps == 1 else "assistant.progress.steps", count=steps)
    idle = max(0.0, current - last_activity_at)
    if idle > STALE_AFTER_S:
        stale = t("assistant.progress.stale", age=_format_age(idle))
        return t("assistant.progress.line_stale", elapsed=elapsed, step=step, steps=steps_text, stale=stale)
    return t("assistant.progress.line", elapsed=elapsed, step=step, steps=steps_text)


def _sending_badge(uid: str, reported: dict[str, str], active_uids: frozenset[str]) -> tuple[str, str]:
    """(badge label, css class) for a request whose stored status is 'sending' while sending runs."""
    report = reported.get(uid)
    if report is not None:
        if report in ("not_done", "question", "answered"):
            return t(f"assistant.queue.status.{report}"), BADGES.get(report, "is-modified")
        return t("assistant.queue.ui.handled_checking"), "is-added"
    if uid in active_uids:
        return t("assistant.queue.ui.in_progress"), "is-modified"
    return t("assistant.queue.ui.waiting"), "is-undone"


class QueueBox:
    """State and UI of the request list of one assistant panel."""

    def __init__(self, panel: Any) -> None:
        self.panel = panel
        self.items: list[dict[str, Any]] = []
        self.error = ""  # the list file cannot be read
        self.note = ""  # result of the last sending / accept all, until the next one
        self.view: Any = None  # QueueView of the shown state
        self.spots: dict[str, dict[str, Any]] = {}  # {uid: {"bounds", "global_id", "z", "marking"}}
        self.marks: dict[str, list[dict[str, Any]]] = {}
        self.numbers: list[dict[str, Any]] = []
        self.markings: list[dict[str, Any]] = []
        self.without: list[str] = []
        self.editing: str | None = None
        self.edit_text = ""
        self.working = False  # sending or changing the plan: the buttons of the list are locked
        self._lock = asyncio.Lock()  # one change at a time, in the order of the clicks
        self._last: Any = None  # the change clicked last
        self._going = ""  # the request whose location was clicked last
        self.hidden = _HIDDEN.setdefault(panel.key, set())
        self._loading = 0
        self._seen: Any = None
        self._counted: tuple[Any, str] | None = None
        self._activity_label: Any = None

    @property
    def queue(self) -> Any:
        return self.panel.service.queue

    def marking_ids(self) -> set[str]:
        return self.queue.marking_ids()

    def _notify(self, text: str, kind: str = "warning") -> None:
        with self.panel._context():
            try:
                ui.notify(text, type=kind, multi_line=True)
            except RuntimeError:  # no page left to notify
                pass

    # --------------------------------------------------------------------------------------------------- load and draw
    def _stamp(self) -> tuple[Any, ...]:
        state = self.queue.sending
        return self.queue.stamp(), None if state is None else (
            state.done, state.total, *state.status_snapshot()
        )

    def _load(self, hidden: frozenset[str]) -> dict[str, Any]:
        """Everything the views need (worker thread)."""
        items = self.queue.items()
        if not items:
            return {"view": None, "spots": {}, "marks": {}}
        view = self.queue.view(hidden)
        return {"view": view, "spots": self.queue.spots(view, items), "marks": self.queue.marks(view, items)}

    async def sync(self) -> None:
        """Bring the list and the views in line with what is stored and with the eyes."""
        self._loading += 1
        number = self._loading
        self._seen = self._stamp()
        try:
            loaded = await run.io_bound(self._load, frozenset(self.hidden))
        except Exception as error:  # noqa: BLE001 - a state that cannot be built is never shown half
            LOGGER.warning("assistant queue: view not built (%s)", type(error).__name__)
            if number == self._loading and self.hidden:
                self.show_all_again()
                return
            loaded = {"view": None, "spots": {}, "marks": {}}
        if loaded is None or number != self._loading or not self.panel.is_live():
            return
        self._read()
        with_change = {item["uid"] for item in self.items if item["status"] in ("proposed", "applied")}
        self.hidden &= with_change
        had = bool(self.numbers or self.without or any(self.marks.values()))
        self.view, self.spots, self.marks = loaded["view"], loaded["spots"], loaded["marks"]
        self._place_numbers()
        applied = {item["uid"] for item in self.items if item["status"] == "applied"}
        self.without = sorted(applied & self.view.hidden) if self.view is not None else []
        with self.panel._context():
            if had or self.items:
                self.panel.sync_views()
            if self.editing is None:
                self.box.refresh()
        await self._count_packets()

    def _place_numbers(self) -> None:
        self.numbers, self.markings = [], []
        taken: dict[tuple[float, float], int] = {}
        for item in self.items:
            spot = self.spots.get(item["uid"])
            if spot is None:
                continue
            x0, y0, x1, y1 = spot["bounds"]
            point = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
            at = (round(point[0], 1), round(point[1], 1))
            self.numbers.append({"point": list(point), "label": str(item["number"]), "shift": taken.get(at, 0),
                                 "color": NUMBER_COLORS.get(item["status"], "#26b7ef")})
            taken[at] = taken.get(at, 0) + 1
            if spot["marking"] and item["status"] != "applied":
                self.markings.append(item["selection"])

    async def _poll(self) -> None:
        """Another tab, a finished packet or a changed plan."""
        if self._stamp() != self._seen:
            await self.sync()
            return
        state = self.queue.sending
        label = getattr(self, "_activity_label", None)
        if state is not None and label is not None and not label.is_deleted:
            label.set_text(activity_line(state))

    async def _count_packets(self) -> None:
        chosen = [(item["uid"], item["text"]) for item in self.items if self._is_chosen(item)]
        if not chosen or self.queue.sending is not None:
            return
        key = (tuple(chosen), self.panel._model_line())
        if self._counted is None or self._counted[0] != key:
            try:
                counted = await run.io_bound(self.queue.packet_count)
            except Exception as error:  # noqa: BLE001 - sending reports the real problem
                LOGGER.info("assistant queue: packets unknown (%s)", type(error).__name__)
                counted = None
            self._counted = (key, "" if counted is None else t(
                "assistant.queue.ui.packets_one" if counted[1] == 1 else "assistant.queue.ui.packets", count=counted[1]))
        label = getattr(self, "_packets_label", None)
        if label is not None and not label.is_deleted:
            label.set_text(self._counted[1])

    @staticmethod
    def _is_chosen(item: dict[str, Any]) -> bool:
        from samcloud.assistant.request_queue import SENDABLE

        return bool(item["send"]) and item["status"] in SENDABLE

    def _read(self) -> None:
        from samcloud.assistant.request_queue import error_text

        try:
            self.items, self.error = self.queue.items(), ""
        except Exception as error:  # noqa: BLE001 - the chat card must render
            self.items, self.error = [], error_text(error)

    # -------------------------------------------------------------------------------------------------------- actions
    async def _work(self, action: Callable[..., Any], *args: Any, plan: bool = False, ask: Callable[[], None] | None = None,
                    **kwargs: Any) -> tuple[bool, Any]:
        """Run one change of the list in a worker thread: (True, result), or (False, None) with a message.  A change
        clicked while another one is being stored waits for it.  ``ask`` is called instead of the message when the change
        turns out to need the user's confirmation."""
        from samcloud.assistant.request_queue import error_text

        call = (action, args, kwargs)
        if self._lock.locked() and call == self._last and action != self.queue.move:  # a double click
            return False, None
        self._last = call
        async with self._lock:
            if plan and (self.working or self.queue.sending is not None):
                self._notify(t("assistant.agent.busy"))
                return False, None
            if plan and self.panel.is_locked():
                self._notify(t("assistant.panel.locked_hint"))
                return False, None
            if plan:
                self.working = True
                self.box.refresh()
            try:
                return True, await run.io_bound(action, *args, **kwargs)
            except Exception as error:  # noqa: BLE001 - never a stack trace in the UI
                LOGGER.info("assistant queue: %s refused (%s)", getattr(action, "__name__", "action"), type(error).__name__)
                if ask is not None and getattr(error, "key", "") == "assistant.agent.confirm_required":
                    ask()
                else:
                    self._notify(error_text(error))
                return False, None
            finally:
                if plan:
                    self.working = False

    async def _change(self, action: Callable[..., Any], *args: Any, focus: str = "", **kwargs: Any) -> bool:
        done, _result = await self._work(action, *args, **kwargs)
        await self.sync()
        if focus:
            with self.panel._context():
                ui.run_javascript(_FOCUS_JS % focus)
        return done

    async def add(self) -> None:
        """Current location and instruction -> a new request; both fields are free again at once."""
        panel = self.panel
        places, draft = [dict(entry) for entry in panel.selection], panel.draft
        done, item = await self._work(self.queue.add, places, draft)
        if not done:
            return
        # a marking now belongs to the request, so it is not deleted; what was selected or typed meanwhile stays
        panel.selection = [entry for entry in panel.selection if entry not in places]
        if panel.draft == draft:
            panel._set_draft("")
        with panel._context():
            if panel.guided:
                panel.set_guided(False)
            panel.selection_changed()
            panel.text_area.set_value(panel.draft)
            text = t("assistant.queue.ui.added", number=item["number"])
            if panel.photos:
                text += " " + t("assistant.queue.ui.photos_stay")
            ui.notify(text, type="positive")
        await self.sync()

    def start_edit(self, item: dict[str, Any]) -> None:
        self.editing, self.edit_text = item["uid"], item["text"]
        self.box.refresh()

    async def save_edit(self, uid: str, *, place: bool) -> None:
        """Store the new text, with ``place`` also the current selection as the new location."""
        text = self.edit_text if self.editing == uid else None
        selections = [dict(entry) for entry in self.panel.selection] if place else None
        done, _result = await self._work(self.queue.edit, uid, text=text, selections=selections)
        if not done:
            return
        if self.editing == uid and self.edit_text == text:  # not another editor opened, or text typed, meanwhile
            self.editing = None
        if place:
            self.panel.selection = [entry for entry in self.panel.selection if entry not in selections]
            with self.panel._context():
                self.panel.selection_changed()
        await self.sync()

    def stop_edit(self) -> None:
        self.editing = None
        self.box.refresh()

    async def go_to(self, uid: str) -> None:
        """Move the shown view to the location of a request; of several clicked while the locations load, to the last."""
        self._going = uid
        spot = self.spots.get(uid)
        if spot is None:  # perhaps only not loaded yet: the page just opened or the list just changed
            done, loaded = await self._work(self._load, frozenset(self.hidden))
            if not done or loaded is None:
                return
            spot = loaded["spots"].get(self._going)
        if spot is None:
            self._notify(t("assistant.queue.location_lost"))
            return
        with self.panel._context():
            self.panel.focus_on(spot)

    async def toggle(self, uid: str) -> None:
        """The eye: show the views with or without this request's change.  Nothing stored changes."""
        self.hidden ^= {uid}
        self.box.refresh()
        await self.sync()
        with self.panel._context():
            ui.run_javascript(_FOCUS_JS % f"sam-ai-eye-{uid}")

    def show_all_again(self) -> None:
        """A state without some changes could not be drawn: back to the real one, and say so."""
        self.hidden.clear()
        self.without = []
        self._notify(t("assistant.queue.ui.eye_failed"))
        with self.panel._context():
            ui.timer(0, self.sync, once=True)

    def _needs_confirmation(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [item for item in items if item["change"].get("confirm")]

    async def accept(self, item: dict[str, Any]) -> None:
        def ask() -> None:
            self._confirm([item], confirmed)

        async def confirmed(ok: bool = True) -> None:  # the replay can need it although the proposal did not
            done, _edit = await self._work(self.queue.accept, item["uid"], confirmed=ok, plan=True, ask=None if ok else ask)
            if done:
                self.hidden.discard(item["uid"])
                self._plan_changed([self.panel])
                self._notify(t("assistant.queue.ui.accepted", number=item["number"]), "positive")
            else:
                self.box.refresh()

        if self._needs_confirmation([item]):
            ask()
        else:
            await confirmed(False)

    async def accept_all(self) -> None:
        """Every open proposal the user sees as its own edit; removals and large changes are confirmed once, together."""
        seen = self._open()
        waiting = self._needs_confirmation(seen)

        async def confirmed() -> None:
            done, result = await self._work(self.queue.accept_all, [item["uid"] for item in seen],
                                            confirmed=[item["uid"] for item in waiting], plan=True)
            if not done:
                self.box.refresh()
                return
            applied, failed = result
            lines = [t("assistant.queue.ui.accepted_all", count=len(applied))]
            lines += [t("assistant.queue.ui.not_accepted", number=number, reason=reason) for number, reason in failed.items()]
            self.note = "\n".join(lines)
            if applied:
                self.hidden.clear()
                self._plan_changed([self.panel])
            else:
                await self.sync()
            self._notify(lines[0], "warning" if failed else "positive")

        if waiting:
            self._confirm(waiting, confirmed, note=self._hidden_note())
        else:
            await confirmed()

    def _confirm(self, items: list[dict[str, Any]], confirmed: Callable[[], Any], note: str = "") -> None:
        with (  # in the card, not in the list: a refresh of the list must not close it
            self.panel._context(),
            ui.dialog() as dialog,
            ui.card().classes("gap-3").style("min-width:min(380px,90vw)").mark("assistant-queue-confirm"),
        ):
            ui.label(t("assistant.panel.confirm_title")).classes("sam-section-title")
            ui.label(t("assistant.queue.ui.confirm_body")).classes("text-sm")
            for item in items:
                ui.label(f"{item['number']}. {self._change_text(item)}").classes("text-sm").style("color:#ef6b73")
            if note:
                ui.label(note).classes("text-sm")

            async def go() -> None:
                dialog.close()
                await confirmed()

            with ui.row().classes("justify-end w-full gap-2"):
                ui.button(t("assistant.panel.confirm_cancel"), on_click=dialog.close).props("flat no-caps").mark(
                    "assistant-queue-confirm-cancel")
                ui.button(t("assistant.panel.confirm_ok"), icon="check", on_click=go).props(
                    "unelevated no-caps color=positive").mark("assistant-queue-confirm-ok")
        dialog.open()

    async def remove_finished(self) -> None:
        done, count = await self._work(self.queue.remove_finished)
        if done:
            self._notify(t("assistant.queue.ui.removed_finished", count=count), "positive")
        await self.sync()

    async def reject(self, item: dict[str, Any]) -> None:
        done, dropped = await self._work(self.queue.reject, item["uid"])
        if done and dropped:
            self._notify(t("assistant.queue.ui.rejected_too", numbers=", ".join(map(str, dropped))))
        await self.sync()

    async def undo(self, item: dict[str, Any]) -> None:
        if self.working or self.queue.sending is not None:
            self._notify(t("assistant.agent.busy"))
            return
        record = self.panel._edit_record(str(item["edit_id"]))
        if record is not None:
            await self.panel.undo_clicked(record)

    def _plan_changed(self, panels: list[Any]) -> None:
        """Stored edits changed: refresh the cards and start the automatic DXF / IFC update once."""
        for panel in panels:
            with panel._context():
                panel._after_plan_change()
        try:
            with panels[0]._context():
                panels[0].request_exports()
        except Exception as error:  # noqa: BLE001 - the edits are stored; "Export again" stays possible
            LOGGER.warning("assistant queue: automatic update not started (%s: %s)", type(error).__name__, error)
        for panel in panels:
            with panel._context():
                panel.refresh_all()

    def send(self) -> None:
        """Send the chosen requests in an app-level task: it goes on when the page is left."""
        if self.panel.busy or self.panel.storing or self.working or self.queue.sending is not None:
            self._notify(t("assistant.agent.busy"))
            return
        self.working, self.note, self.editing = True, "", None
        self.box.refresh()
        background_tasks.create(self._send(), name="assistant-queue")

    async def _send(self) -> None:
        from samcloud.app.components.assistant_panel import live_panels

        try:
            async with self._lock:  # what was clicked before is stored first; later changes need not wait for the answer
                pass
            report = await run.io_bound(self.queue.send)
        finally:
            self.working = False
        if report is None:  # the app shuts down; the drafts are safe
            return
        if report.error:
            note = t("assistant.queue.ui.stopped", error=report.error)
        elif report.cancelled:
            note = t("assistant.queue.ui.cancelled")
        else:
            note = t("assistant.queue.ui.finished", count=report.sent)
        if report.left:
            note += " " + t("assistant.queue.ui.left", count=report.left)
        panels = live_panels(self.panel.key) or [self.panel]
        for panel in panels:
            panel.queue.note = note
        if report.applied:
            self._plan_changed(panels)
        else:
            for panel in panels:
                with panel._context():
                    panel.refresh_all()
        panels[0].queue._notify(note, "warning" if report.error else "positive")

    def cancel(self) -> None:
        self.queue.cancel()
        self.box.refresh()

    # ------------------------------------------------------------------------------------------------------- rendering
    def add_button(self) -> None:
        ui.button(t("assistant.queue.ui.add"), icon="playlist_add", on_click=self.add).props("outline no-caps").mark(
            "assistant-queue-add")

    def render(self) -> None:
        """The list below the question; the timers follow other tabs and running packets."""
        self.box()
        ui.timer(0, self.sync, once=True)
        ui.timer(POLL_S, self._poll)

    def _open(self) -> list[dict[str, Any]]:
        return [item for item in self.items if item["status"] == "proposed" and item.get("change")]

    def _hidden_note(self) -> str:
        count = sum(self._is_hidden(item["uid"]) for item in self._open())
        if not count:
            return ""
        return t("assistant.queue.ui.hidden_too_one" if count == 1 else "assistant.queue.ui.hidden_too", count=count)

    def _is_hidden(self, uid: str) -> bool:
        return uid in self.hidden or (self.view is not None and uid in self.view.hidden)

    @staticmethod
    def _change_text(item: dict[str, Any]) -> str:
        from samcloud.app.components.assistant_panel import DETAIL_LIMIT, _history_item

        entries = item["change"]["summary"]
        text = ", ".join(_history_item(entry) for entry in entries[:DETAIL_LIMIT])
        more = len(entries) - DETAIL_LIMIT
        return text if more <= 0 else f"{text} {t('assistant.queue.ui.more', count=more)}"

    @ui.refreshable_method
    def box(self) -> None:
        from samcloud.assistant.request_queue import removable

        self._read()
        if self.error:
            ui.label(self.error).classes("sam-dxf-banner is-warning w-full text-sm").mark("assistant-queue-error")
            return
        if not self.items:
            return
        state = self.queue.sending
        locked = state is not None or self.working
        snapshot = state.status_snapshot() if state is not None else None
        if state is None:
            self._activity_label = None
        with ui.column().classes("sam-ai-box w-full gap-2").mark("assistant-queue"):
            ui.label(t("assistant.queue.ui.title", count=len(self.items))).classes("sam-ai-section")
            with ui.column().classes("gap-0 w-full").props("role=list"):
                for index, item in enumerate(self.items):
                    self._row(item, index, locked, snapshot)
            if self.view is not None and self.view.others:
                ui.label(t("assistant.queue.ui.others", count=self.view.others)).classes("sam-ai-detail")
            if self.without and self.panel.outdoor:
                ui.label(t("assistant.queue.ui.outdoor_outline")).classes("sam-ai-detail").mark("assistant-queue-outline")
            if self.without and self.panel.viewer is not None:
                ui.label(t("assistant.queue.ui.ifc_simple")).classes("sam-ai-detail").mark("assistant-queue-ifc-simple")
            if self.note:
                ui.label(self.note).classes("sam-dxf-banner is-info w-full text-sm").style("white-space:pre-wrap").mark(
                    "assistant-queue-note")
            self._send_row(state, locked)
            self._accept_row(locked)
            if any(removable(item) for item in self.items):
                ui.button(t("assistant.queue.ui.remove_finished"), icon="playlist_remove", on_click=self.remove_finished).props(
                    "flat dense no-caps size=sm").mark("assistant-queue-remove-finished").set_enabled(not locked)

    def _send_row(self, state: Any, locked: bool) -> None:
        from samcloud.assistant.request_queue import SENDABLE

        if state is not None:
            requests_done, requests_total, _active, _reported, cancelling = state.status_snapshot()
            with ui.column().classes("gap-1 w-full").mark("assistant-queue-sending"):
                with ui.row().classes("items-center gap-2 w-full"):
                    ui.spinner(size="sm")
                    if cancelling:
                        text = t("assistant.queue.ui.stopping")
                    elif requests_total:
                        text = t(
                            "assistant.queue.ui.requests_progress_one"
                            if requests_total == 1
                            else "assistant.queue.ui.requests_progress",
                            done=requests_done,
                            total=requests_total,
                        )
                        if state.total > 1:
                            text += f" · {t('assistant.queue.ui.progress', number=min(state.done + 1, state.total), total=state.total)}"
                    else:
                        text = t("assistant.queue.ui.preparing")
                    ui.label(text).classes("text-sm").props("role=status").mark("assistant-queue-progress")
                    ui.element("div").style("flex:1")
                    if not cancelling:
                        ui.button(t("assistant.queue.ui.cancel"), icon="stop", on_click=self.cancel).props(
                            "flat dense no-caps").mark("assistant-queue-cancel")
                bar = ui.linear_progress(
                    value=min(1.0, requests_done / requests_total)
                    if requests_total and requests_done > 0
                    else 0.0,
                    show_value=False,
                ).classes("w-full").mark("assistant-queue-progress-bar")
                if not requests_total or requests_done <= 0:
                    bar.props("indeterminate")
                self._activity_label = ui.label(activity_line(state)).classes("sam-ai-detail").mark(
                    "assistant-queue-activity")
            return
        with ui.row().classes("items-center gap-2 w-full"):
            if not any(item["status"] in SENDABLE for item in self.items):
                return
            count = sum(self._is_chosen(item) for item in self.items)
            button = ui.button(
                t("assistant.queue.ui.send_one" if count == 1 else "assistant.queue.ui.send", count=count),
                icon="send", on_click=self.send).props("unelevated dense no-caps color=primary").mark("assistant-queue-send")
            button.set_enabled(bool(count) and not locked and not self.panel.busy)
            self._packets_label = ui.label(self._counted[1] if count and self._counted else "").classes(
                "sam-ai-detail").mark("assistant-queue-packets")

    def _accept_row(self, locked: bool) -> None:
        count = len(self._open())
        if not count:
            return
        with ui.row().classes("items-center gap-2 w-full"):
            ui.button(t("assistant.queue.ui.accept_all", count=count), icon="done_all", on_click=self.accept_all).props(
                "unelevated dense no-caps color=positive").mark("assistant-queue-accept-all").set_enabled(not locked)
            note = self._hidden_note()
            if note:
                ui.label(note).classes("sam-ai-detail").mark("assistant-queue-hidden-note")

    def _icon(self, icon: str, label: str, on_click: Callable[[], Any], mark: str, enabled: bool = True, focus: str = "") -> ui.button:
        button = ui.button(icon=icon, on_click=on_click).props("flat dense round size=sm").mark(mark)
        button.props["aria-label"] = label
        if focus:
            button.props["data-sam-focus"] = focus
        button.set_enabled(enabled)
        with button:
            ui.tooltip(label)
        return button

    def _row(self, item: dict[str, Any], index: int, locked: bool, snapshot: Any = None) -> None:
        from samcloud.assistant.request_queue import EDITABLE, SENDABLE, WITH_CHANGE

        uid, number, status = item["uid"], item["number"], item["status"]
        queue = self.queue
        with ui.column().classes("sam-ai-edit w-full gap-1").props("role=listitem").mark(f"assistant-queue-item-{number}"):
            with ui.row().classes("items-center gap-1 w-full"):
                if status in SENDABLE:
                    box = ui.checkbox(value=bool(item["send"]), on_change=lambda event: self._change(
                        queue.choose, uid, bool(event.value))).props("dense").mark(f"assistant-queue-choose-{number}")
                    box.props["aria-label"] = t("assistant.queue.ui.choose", number=number)
                    box.set_enabled(not locked)
                place = ui.button(f"{number} · {item['label']}", icon="place", on_click=lambda _event=None: self.go_to(uid)).props(
                    "flat dense no-caps align=left").style("flex:1 1 160px;min-width:0").mark(f"assistant-queue-go-{number}")
                with place:
                    ui.tooltip(t("assistant.queue.ui.go_to"))
                if status == "sending" and snapshot is not None:
                    badge_text, badge_class = _sending_badge(uid, snapshot[3], snapshot[2])
                else:
                    badge_text, badge_class = t(f"assistant.queue.status.{status}"), BADGES.get(status, "is-undone")
                ui.label(badge_text).classes(f"sam-ai-badge {badge_class}").mark(
                    f"assistant-queue-status-{number}")
                with ui.row().classes("items-center gap-0 no-wrap"):
                    self._icon("arrow_upward", t("assistant.queue.ui.up", number=number),
                               lambda _event=None: self._change(queue.move, uid, -1, focus=f"sam-ai-up-{uid}"),
                               f"assistant-queue-up-{number}", index > 0 and not locked, f"sam-ai-up-{uid}")
                    self._icon("arrow_downward", t("assistant.queue.ui.down", number=number),
                               lambda _event=None: self._change(queue.move, uid, 1, focus=f"sam-ai-down-{uid}"),
                               f"assistant-queue-down-{number}", index < len(self.items) - 1 and not locked, f"sam-ai-down-{uid}")
                    if status in EDITABLE:
                        self._icon("edit", t("assistant.queue.ui.edit", number=number), lambda _event=None: self.start_edit(item),
                                   f"assistant-queue-edit-{number}", not locked)
                    if status not in ("sending", "proposed"):
                        self._icon("delete", t("assistant.queue.ui.delete", number=number),
                                   lambda _event=None: self._change(queue.remove, uid), f"assistant-queue-delete-{number}", not locked)
            if self.editing == uid:
                self._editor(item)
                return
            ui.label(item["text"]).classes("text-sm").style("white-space:pre-wrap;overflow-wrap:anywhere")
            if status in WITH_CHANGE and item.get("change"):
                ui.label(self._change_text(item)).classes("sam-ai-detail")
                if item["change"].get("reason"):
                    ui.label(t("assistant.queue.ui.reason", text=item["change"]["reason"])).classes("sam-ai-detail").style(
                        "white-space:pre-wrap;overflow-wrap:anywhere").mark(f"assistant-queue-reason-{number}")
            message = item["message"]
            if status in SENDABLE and self.view is not None and uid not in self.spots:
                message = t("assistant.queue.location_lost")
            if self.view is not None:
                if uid in self.view.follows and uid not in self.hidden:
                    message = t("assistant.queue.ui.hidden_with", number=self.view.follows[uid])
                elif uid in self.view.blocked:
                    message = self.view.blocked[uid]
            if message:
                colour = "" if status == "answered" else "color:#ffb74d;"
                ui.label(message).classes("text-xs").style(f"{colour}white-space:pre-wrap;overflow-wrap:anywhere").mark(
                    f"assistant-queue-message-{number}")
            self._decisions(item, locked)

    def _decisions(self, item: dict[str, Any], locked: bool) -> None:
        from samcloud.assistant.request_queue import WITH_CHANGE

        uid, number, status = item["uid"], item["number"], item["status"]
        with ui.row().classes("items-center gap-1"):
            if status in WITH_CHANGE and item.get("change"):
                shown = not self._is_hidden(uid)
                follows = self.view is not None and uid in self.view.follows and uid not in self.hidden
                eye = ui.button(t("assistant.queue.ui.shown" if shown else "assistant.queue.ui.hidden"),
                                icon="visibility" if shown else "visibility_off",
                                on_click=lambda _event=None: self.toggle(uid)).props(
                    f"dense no-caps size=sm {'unelevated color=primary' if shown else 'outline'}").mark(f"assistant-queue-eye-{number}")
                eye.props["aria-label"] = t("assistant.queue.ui.eye", number=number)
                eye.props["aria-pressed"] = "true" if shown else "false"
                eye.props["data-sam-focus"] = f"sam-ai-eye-{uid}"
                eye.set_enabled(not follows and not locked)
            if status == "proposed":
                accept = ui.button(t("assistant.panel.accept"), icon="check", on_click=lambda _event=None: self.accept(item)).props(
                    "flat dense no-caps size=sm color=positive").mark(f"assistant-queue-accept-{number}")
                reject = ui.button(t("assistant.queue.ui.reject"), icon="close", on_click=lambda _event=None: self.reject(item)).props(
                    "flat dense no-caps size=sm color=negative").mark(f"assistant-queue-reject-{number}")
                accept.set_enabled(not locked)
                reject.set_enabled(not locked)
            elif status in ("applied", "stale"):
                ui.button(t("assistant.panel.undo"), icon="undo", on_click=lambda _event=None: self.undo(item)).props(
                    "flat dense no-caps size=sm").mark(f"assistant-queue-undo-{number}").set_enabled(not locked)
            elif status == "question" and item.get("manual"):
                names = (item.get("place") or {}).get("names") or {}
                name = names.get("en" if current_language() == "en" else "de")
                ui.button(t("assistant.queue.ui.place_named", name=name) if name else t("assistant.queue.ui.place_anyway"), icon="add_location_alt",
                          on_click=lambda _event=None: self._change(self.queue.confirm_place, uid)).props(
                    "flat dense no-caps size=sm").mark(f"assistant-queue-manual-{number}").set_enabled(not locked)
            if status == "lost" or (status in ("draft", "failed") and self.view is not None and uid not in self.spots):
                ui.button(t("assistant.queue.ui.take_place"), icon="my_location",
                          on_click=lambda _event=None: self.save_edit(uid, place=True)).props("flat dense no-caps size=sm").mark(
                    f"assistant-queue-place-{number}").set_enabled(not locked)

    def _editor(self, item: dict[str, Any]) -> None:
        uid = item["uid"]
        ui.textarea(t("assistant.queue.ui.instruction"), value=self.edit_text,
                    on_change=lambda event: setattr(self, "edit_text", str(event.value or ""))).props(
            "outlined dense autogrow rows=2 autofocus").classes("w-full").mark("assistant-queue-edit-text")
        ui.label(t("assistant.queue.ui.edit_hint")).classes("sam-ai-detail")
        with ui.row().classes("items-center gap-1"):
            ui.button(t("assistant.queue.ui.save"), icon="check", on_click=lambda _event=None: self.save_edit(uid, place=False)).props(
                "unelevated dense no-caps size=sm color=primary").mark("assistant-queue-edit-save")
            ui.button(t("assistant.queue.ui.save_place"), icon="my_location",
                      on_click=lambda _event=None: self.save_edit(uid, place=True)).props("outline dense no-caps size=sm").mark(
                "assistant-queue-edit-place")
            ui.button(t("assistant.panel.confirm_cancel"), on_click=self.stop_edit).props("flat dense no-caps size=sm").mark(
                "assistant-queue-edit-cancel")


__all__ = ["QueueBox", "activity_line"]
