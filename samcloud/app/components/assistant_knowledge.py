# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""UI of the self-improving AI review: what was learned, the learning switch, the export into the repository and the
list "Was du verbessert haben wolltest / What you wanted improved".

* :func:`render_knowledge_box` (settings card): counts of lessons (local / shipped) and helper scripts (candidate /
  adopted / retired), the score trend of the last reviews, the switch "learn from every run" and the button "In Repo
  übernehmen / Export to repo" with the list of files it wrote.  Returns the switch; the settings card saves its
  value with the other settings.
* :func:`render_wishes` (settings card and chat panel): the lessons from the user's own chat wishes with date, rule,
  example and how often each helped since; a lesson can be switched off or removed.  "Remove" marks the record
  deleted, nothing is taken out of a file.

Opening a page only reads; nothing is written before the user clicks.
"""

from __future__ import annotations

import logging
from typing import Any

from nicegui import run, ui

from samcloud.app.i18n import t

LOGGER = logging.getLogger(__name__)

MAX_WISHES_SHOWN = 40
TREND_SHOWN = 6


def _number(value: Any) -> str:
    return "–" if value is None else f"{float(value):.1f}"


def trend_text(rows: list[dict[str, Any]], limit: int = TREND_SHOWN) -> str:
    """``"72.4 → 81.0 · 80.2 → 84.5"`` for the last reviews (oldest first), or the "none yet" text."""
    shown = [row for row in rows or [] if row.get("before") is not None or row.get("after") is not None][-limit:]
    if not shown:
        return t("ai_review.knowledge.trend_none")
    return t("ai_review.knowledge.trend",
             trend=" · ".join(f"{_number(row.get('before'))} → {_number(row.get('after'))}" for row in shown))


def overview_texts(overview: dict[str, Any]) -> dict[str, str]:
    """The stat lines of the box from :func:`samcloud.assistant.knowledge.insights.overview`."""
    lessons = dict(overview.get("lessons") or {})
    scripts = dict(overview.get("scripts") or {})
    return {
        "lessons": t("ai_review.knowledge.stats_lessons", local=int(lessons.get("local") or 0),
                     wishes=int(lessons.get("user_chat") or 0), repo=int(lessons.get("repo") or 0)),
        "scripts": t("ai_review.knowledge.stats_scripts", candidate=int(scripts.get("candidate") or 0),
                     adopted=int(scripts.get("adopted") or 0), retired=int(scripts.get("retired") or 0)),
        "trend": trend_text(list(overview.get("trend") or [])),
        "folder": t("ai_review.knowledge.folder", path=str(overview.get("dir") or "")),
    }


def export_texts(report: dict[str, Any]) -> tuple[str, list[str], str]:
    """(headline, file lines, tone) for the result of an export.  After a successful export the last line says where
    the files were saved and that the user reviews, commits and pushes them himself (the app never runs git)."""
    paths = [str(path) for path in report.get("paths") or []]
    errors = [str(item) for item in report.get("errors") or []]
    if errors and not paths:
        return t("ai_review.knowledge.export_failed", detail=", ".join(errors)), [], "negative"
    if not paths:
        return t("ai_review.knowledge.export_nothing"), [], "warning" if errors else ""
    head = t("ai_review.knowledge.export_done", added=int(report.get("lessons_added") or 0),
             merged=int(report.get("lessons_merged") or 0), scripts=int(report.get("scripts") or 0))
    if errors:
        head = f"{head} {t('ai_review.knowledge.export_failed', detail=', '.join(errors))}"
    lines = [t("ai_review.knowledge.export_file", path=path) for path in paths]
    lines.append(t("ai_review.knowledge.saved_hint", paths=", ".join(saved_folders(paths))))
    return head, lines, "warning" if errors else "positive"


def saved_folders(paths: list[str]) -> list[str]:
    """The repository folders of the written files (`knowledge_base`, `scripts_library`), in order, once each."""
    folders: list[str] = []
    for path in paths:
        text = str(path).replace("\\", "/")
        folder = text
        for marker in ("/knowledge_base/", "/scripts_library/"):
            if marker in text:
                folder = text[: text.index(marker) + len(marker) - 1]
                break
        else:
            folder = text.rsplit("/", 1)[0]
        if folder not in folders:
            folders.append(folder)
    return folders


def preview_texts(preview: dict[str, Any], *, shown: int = 8) -> tuple[list[str], bool]:
    """(lines, anything to export?) of :func:`samcloud.assistant.knowledge.export.export_preview` for the dialog that
    opens before the export: counts of lessons (new / already in the repo / staying local) and scripts (new / changed /
    already in the repo / staying local), the new lesson texts and script names, the target folders and that the
    user's own chat sentences stay on this computer."""
    scripts = dict(preview.get("scripts") or {})
    new_scripts, changed = list(scripts.get("new") or []), list(scripts.get("changed") or [])
    blocked = [item for item in scripts.get("blocked") or [] if isinstance(item, dict)]
    lines = [
        t("ai_review.knowledge.preview_lessons", new=int(preview.get("lessons_new") or 0),
          merged=int(preview.get("lessons_merged") or 0), local=int(preview.get("lessons_local") or 0)),
        t("ai_review.knowledge.preview_scripts", new=len(new_scripts), changed=len(changed),
          unchanged=len(scripts.get("unchanged") or []), blocked=len(blocked)),
    ]
    lines += [t("ai_review.knowledge.preview_new_lesson", text=text) for text in list(preview.get("new_texts") or [])[:shown]]
    lines += [t("ai_review.knowledge.preview_script_new", name=name) for name in new_scripts[:shown]]
    lines += [t("ai_review.knowledge.preview_script_changed", name=name) for name in changed[:shown]]
    lines += [t("ai_review.knowledge.preview_script_blocked", name=item.get("name", ""), reason=item.get("reason", ""))
              for item in blocked[:shown]]
    if int(preview.get("wishes_local") or 0):
        lines.append(t("ai_review.knowledge.preview_wishes", count=int(preview["wishes_local"])))
    lines += [t("ai_review.knowledge.preview_target", path=path) for path in list(preview.get("targets") or [])]
    anything = bool(int(preview.get("lessons_new") or 0) or int(preview.get("lessons_merged") or 0) or new_scripts or changed)
    return lines, anything


def _overview() -> dict[str, Any]:
    from samcloud.assistant.knowledge.insights import overview

    return overview()


def _preview() -> dict[str, Any]:
    from samcloud.assistant.knowledge.export import export_preview

    return export_preview()


def _export() -> dict[str, Any]:
    from samcloud.assistant.knowledge.export import export_report

    return export_report()


def render_knowledge_box(saved: Any) -> Any:
    """The "Selbstlernend / Self-improving" block of the settings card; returns the learning switch."""
    with ui.column().classes("w-full gap-1").mark("assistant-knowledge-box"):
        ui.label(t("ai_review.knowledge.title")).classes("text-base font-medium")
        ui.label(t("ai_review.knowledge.intro")).classes("text-sm sam-muted")
        switch = ui.switch(t("ai_review.knowledge.enabled"), value=bool(getattr(saved, "knowledge_enabled", True))).mark(
            "assistant-knowledge-enabled")
        ui.label(t("ai_review.knowledge.enabled_hint")).classes("text-sm sam-muted").mark("assistant-knowledge-hint")
        labels = {name: ui.label("").classes("text-sm" if name != "folder" else "text-xs sam-muted").mark(
            f"assistant-knowledge-{name}") for name in ("lessons", "scripts", "trend", "folder")}

        def fill() -> None:
            try:
                texts = overview_texts(_overview())
            except Exception as error:  # noqa: BLE001 - the numbers are informative
                LOGGER.info("assistant knowledge box: overview unavailable (%s)", type(error).__name__)
                return
            for name, label in labels.items():
                label.set_text(texts[name])

        fill()
        with ui.row().classes("items-center gap-2"):
            button = ui.button(t("ai_review.knowledge.export"), icon="publish").props("outline no-caps").mark(
                "assistant-knowledge-export")
        ui.label(t("ai_review.knowledge.export_hint")).classes("text-sm sam-muted").mark("assistant-knowledge-export-hint")
        status = ui.label("").classes("text-sm").mark("assistant-knowledge-export-status")
        files = ui.column().classes("gap-0 w-full").mark("assistant-knowledge-export-files")

        async def export() -> None:
            button.disable()
            status.classes(replace="text-sm")
            status.set_text(t("ai_review.knowledge.exporting"))
            try:
                report = await run.io_bound(_export)
            except Exception as error:  # noqa: BLE001 - never crash the page
                report = {"paths": [], "errors": [type(error).__name__]}
            finally:
                button.enable()
            head, lines, tone = export_texts(report or {})
            status.set_text(head)
            status.classes(replace="text-sm" + (f" text-{tone}" if tone else ""))
            files.clear()
            with files:
                for line in lines:
                    ui.label(line).classes("text-xs sam-muted").mark("assistant-knowledge-export-file")
            fill()

        async def ask_first() -> None:
            """Show what would be exported (nothing is written yet); the export runs only after "Save now"."""
            try:
                preview = await run.io_bound(_preview)
            except Exception as error:  # noqa: BLE001 - never crash the page
                preview = {"errors": [type(error).__name__]}
            lines, anything = preview_texts(preview or {})
            with ui.dialog() as dialog, ui.card().classes("max-w-2xl").mark("assistant-knowledge-preview"):
                ui.label(t("ai_review.knowledge.preview_title")).classes("text-base font-medium")
                for line in lines:
                    ui.label(line).classes("text-sm").mark("assistant-knowledge-preview-line")
                if not anything:
                    ui.label(t("ai_review.knowledge.export_nothing")).classes("text-sm sam-muted").mark(
                        "assistant-knowledge-preview-nothing")
                with ui.row().classes("w-full justify-end gap-2"):
                    ui.button(t("ai_review.knowledge.preview_cancel"), on_click=dialog.close).props("flat no-caps").mark(
                        "assistant-knowledge-preview-cancel")

                    async def confirm() -> None:
                        dialog.close()
                        await export()

                    save = ui.button(t("ai_review.knowledge.preview_confirm"), icon="save", on_click=confirm).props(
                        "no-caps").mark("assistant-knowledge-preview-confirm")
                    if not anything:
                        save.disable()
            dialog.open()

        button.on_click(ask_first)
        with ui.expansion(t("ai_review.knowledge.wishes_title"), icon="rule", value=False).classes("w-full").mark(
                "assistant-knowledge-wishes"):
            render_wishes(on_change=fill)
    return switch


def kind_label(kind: str) -> str:
    """The shown name of a review kind (indoor / outdoor); literal keys, so the i18n check finds them."""
    labels = {"indoor": t("ai_review.knowledge.wish_kind_indoor"), "outdoor": t("ai_review.knowledge.wish_kind_outdoor")}
    return labels.get(str(kind), str(kind))


def wish_rows(kind: str | None = None) -> list[dict[str, Any]]:
    """The user's chat wishes as rows for the list (newest first): ``{"id", "kind", "date", "rule", "wish", "example",
    "helped", "disabled"}``."""
    from samcloud.assistant.knowledge.insights import wishes

    rows = []
    for lesson in wishes(kind)[:MAX_WISHES_SHOWN]:
        rows.append({"id": lesson.id, "kind": lesson.kind, "date": str(lesson.created or "")[:10], "rule": lesson.text,
                     "wish": lesson.wish, "example": lesson.examples[0] if lesson.examples else "",
                     "helped": int(lesson.helped), "disabled": lesson.status == "disabled"})
    return rows


def set_wish_status(lesson_id: str, status: str, kind: str | None = None) -> bool:
    """Mark a lesson ``"active"`` / ``"disabled"`` / ``"deleted"`` (the record stays in its file)."""
    from samcloud.assistant.knowledge import set_lesson_status

    try:
        return set_lesson_status(lesson_id, status, kind) is not None
    except Exception as error:  # noqa: BLE001 - never crash the page
        LOGGER.warning("assistant knowledge: lesson status not changed (%s)", type(error).__name__)
        return False


def render_wishes(kind: str | None = None, *, on_change: Any = None, prefix: str = "assistant-wish") -> Any:
    """The list "what you wanted improved" (optionally only one review kind); returns the refreshable container."""

    @ui.refreshable
    def body() -> None:
        try:
            rows = wish_rows(kind)
        except Exception as error:  # noqa: BLE001
            LOGGER.info("assistant knowledge: wishes unavailable (%s)", type(error).__name__)
            rows = []
        with ui.column().classes("gap-2 w-full").mark(f"{prefix}-list"):
            if not rows:
                ui.label(t("ai_review.knowledge.wishes_empty")).classes("text-sm sam-muted").mark(f"{prefix}-empty")
            for row in rows:
                with ui.column().classes("gap-0 w-full").mark(f"{prefix}-{row['id']}"):
                    with ui.row().classes("items-center gap-2 w-full no-wrap"):
                        head = t("ai_review.knowledge.wish_helped", date=row["date"] or "–", count=row["helped"])
                        if kind is None:
                            head = f"{kind_label(row['kind'])} · {head}"
                        if row["disabled"]:
                            head = f"{head} · {t('ai_review.knowledge.wish_disabled')}"
                        ui.label(head).classes("text-xs sam-muted").mark(f"{prefix}-head")
                        ui.element("div").style("flex:1")
                        ui.button(t("ai_review.knowledge.enable" if row["disabled"] else "ai_review.knowledge.disable"),
                                  on_click=lambda _event=None, item=row: change(
                                      item, "active" if item["disabled"] else "disabled")).props(
                            "flat dense no-caps size=sm").mark(f"{prefix}-toggle-{row['id']}")
                        ui.button(t("ai_review.knowledge.delete"), icon="delete_outline",
                                  on_click=lambda _event=None, item=row: change(item, "deleted")).props(
                            "flat dense no-caps size=sm color=negative").mark(f"{prefix}-delete-{row['id']}")
                    ui.label(t("ai_review.knowledge.wish_rule", rule=row["rule"])).classes("text-sm").mark(f"{prefix}-rule")
                    if row["wish"]:
                        ui.label(t("ai_review.knowledge.wish_wish", wish=row["wish"])).classes("text-xs sam-muted").style(
                            "font-style:italic").mark(f"{prefix}-wish")
                    if row["example"]:
                        ui.label(t("ai_review.knowledge.wish_example", example=row["example"])).classes(
                            "text-xs sam-muted").mark(f"{prefix}-example")

    def change(row: dict[str, Any], status: str) -> None:
        if set_wish_status(str(row["id"]), status, str(row["kind"])):
            ui.notify(t({"deleted": "ai_review.knowledge.deleted", "disabled": "ai_review.knowledge.disabled",
                         "active": "ai_review.knowledge.enabled_again"}[status]))
        body.refresh()
        if callable(on_change):
            try:
                on_change()
            except Exception:  # noqa: BLE001 - the counters are cosmetic
                pass

    body()
    return body


def wishes_count(kind: str | None = None) -> int:
    try:
        return len(wish_rows(kind))
    except Exception:  # noqa: BLE001
        return 0


__all__ = ["export_texts", "kind_label", "overview_texts", "preview_texts", "saved_folders", "render_knowledge_box", "render_wishes", "set_wish_status", "trend_text",
           "wish_rows", "wishes_count"]
