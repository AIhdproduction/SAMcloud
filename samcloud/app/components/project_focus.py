# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The "what matters most" and "what is special" fields of the create form and the AI model dialog
(samcloud.assistant.focus)."""

from __future__ import annotations

from typing import Any

from nicegui import ui

from samcloud.app.i18n import t
from samcloud.assistant import focus as project_focus


class FocusField:
    """Preset chips that put their text into the editable free text; :meth:`value` is what gets stored."""

    def __init__(self, class_set: str | None = None, value: dict[str, Any] | None = None) -> None:
        value = value or {}
        self.class_set = class_set
        self.presets: list[str] = list(value.get("presets") or [])
        with ui.column().classes("w-full gap-1").mark("project-focus"):
            ui.label(t("assistant.focus.title")).classes("text-sm font-medium")
            self.chips()
            self.text = (
                ui.textarea(t("assistant.focus.text_label"), value=str(value.get("text") or ""))
                .props(f"outlined autogrow counter maxlength={project_focus.MAX_TEXT}")
                .classes("w-full")
                .mark("project-focus-text")
            )
            ui.label(t("assistant.focus.hint")).classes("text-xs sam-muted")
            ui.label(t("assistant.focus.hints_title")).classes("text-sm font-medium mt-2")
            self.hints = (
                ui.textarea(t("assistant.focus.hints_label"), value=str(value.get("hints") or ""),
                            placeholder=t("assistant.focus.hints_placeholder"))
                .props(f"outlined stack-label input-style=min-height:9rem counter maxlength={project_focus.MAX_HINTS}")
                .classes("w-full")
                .mark("project-focus-hints")
            )
            ui.label(t("assistant.focus.hints_hint")).classes("text-xs sam-muted")

    @ui.refreshable_method
    def chips(self) -> None:
        with ui.row().classes("gap-2 w-full"):
            for key in project_focus.presets_for(self.class_set):
                ui.button(
                    t(f"assistant.focus.preset.{key}"),
                    icon="check" if key in self.presets else None,
                    on_click=lambda _event=None, name=key: self.toggle(name),
                ).props(
                    f"dense no-caps {'unelevated color=primary' if key in self.presets else 'outline'} "
                    f"aria-pressed={'true' if key in self.presets else 'false'}"
                ).mark(f"project-focus-{key}")

    def toggle(self, key: str) -> None:
        sentence = t(f"assistant.focus.text.{key}")
        text = str(self.text.value or "").strip()
        if key in self.presets:
            self.presets.remove(key)
            self.text.value = " ".join(text.replace(sentence, "").split())
        else:
            self.presets.append(key)
            self.text.value = f"{text} {sentence}".strip()[: project_focus.MAX_TEXT]
        self.chips.refresh()

    def set_class_set(self, class_set: str | None) -> None:
        """Offer the presets of the project kind; presets that do not fit it are taken out again."""
        self.class_set = class_set
        offered = project_focus.presets_for(class_set)
        for key in [item for item in self.presets if item not in offered]:
            self.toggle(key)
        self.chips.refresh()

    def value(self) -> dict[str, Any]:
        return {"presets": list(self.presets), "text": str(self.text.value or ""), "hints": str(self.hints.value or "")}


__all__ = ["FocusField"]
