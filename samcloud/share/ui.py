# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""NiceGUI parts of "Punktwolke per QR-Code teilen": button, share dialog, Cloudflare setup dialog, settings card."""

from __future__ import annotations

import base64
import html
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from nicegui import run, ui

from samcloud.acquisition.scan import is_scan
from samcloud.app.i18n import current_language, t, translate_or
from samcloud.core.project_manager import ProjectManager
from samcloud.share import credentials as creds
from samcloud.share import export
from samcloud.share.job import (
    POINTCLOUD,
    PROJECT,
    SPLAT,
    ShareKind,
    delete_share,
    extend_share,
    get_share,
    share_available,
    share_manager,
    share_state,
)
from samcloud.share.photos import estimate
from samcloud.share.project import project_share_available
from samcloud.share.providers import ProviderError, max_file_bytes
from samcloud.share.splat import PRESELECTED, file_sizes, shared_files, splat_outdated, splat_share_available
from samcloud.splat.licence import licence_of
from samcloud.splat.meta import load_splat_meta

LOGGER = logging.getLogger(__name__)
FIELD_KEYS = creds.FIELDS


def provider_name(config: dict[str, Any] | None = None) -> str:
    """Provider in effect (environment override, else ``config/share.yaml``)."""
    config = config if config is not None else export.load_share_config()
    return str(os.environ.get("SAMCLOUD_SHARE_PROVIDER") or config.get("provider") or "cloudflare_r2")


def _splat_label(key: str, megabytes: float) -> str:
    return t(f"share.splat.file_{key}", size=max(1, round(megabytes)))


def needs_credentials() -> bool:
    """True when the selected provider is Cloudflare R2 and no (complete) credentials are stored."""
    return provider_name() == "cloudflare_r2" and creds.load_credentials() is None


def _format_date(value: Any) -> str:
    try:
        return datetime.fromisoformat(str(value)).astimezone().strftime("%d.%m.%Y")
    except ValueError:
        return str(value)


# ------------------------------------------------------------------------------------------------
# Cloudflare setup
# ------------------------------------------------------------------------------------------------

def open_setup_dialog(on_saved: Any | None = None) -> ui.dialog:
    """Dialog with the five credential fields, step-by-step help, connection test and save."""
    stored = creds.load_credentials() or {}
    fields: dict[str, ui.input] = {}
    with ui.dialog().props("persistent") as dialog, ui.card().classes("w-[40rem] max-w-full gap-2").mark("share-setup-dialog"):
        ui.label(t("share.setup.title")).classes("text-lg font-medium")
        ui.label(t("share.setup.intro")).classes("text-sm")
        with ui.expansion(t("share.guide.title"), icon="help_outline").classes("w-full").mark("share-guide"):
            ui.html(guide_html(), sanitize=False).classes("text-sm")
        for key in FIELD_KEYS:
            field = ui.input(t(f"share.setup.field_{key}"), value=stored.get(key, "")).classes("w-full").mark(f"share-field-{key}")
            if key == "secret_access_key":
                field.props("type=password")
            fields[key] = field
        result = ui.label("").classes("text-sm").mark("share-setup-result")

        def values() -> dict[str, str]:
            return creds.normalize({key: field.value for key, field in fields.items()})

        def check_values() -> dict[str, str] | None:
            data = values()
            if not creds.is_complete(data):
                result.set_text(t("share.setup.incomplete"))
                result.classes(replace="text-sm text-negative")
                return None
            return data

        async def test() -> None:
            data = check_values()
            if data is None:
                return
            result.set_text(t("share.setup.testing"))
            result.classes(replace="text-sm")
            try:
                message, warning = await run.io_bound(_test_connection, data)
            except ProviderError as error:
                result.set_text(str(error))
                result.classes(replace="text-sm text-negative")
                return
            if warning:
                result.set_text(f"{message} {warning}")
                result.classes(replace="text-sm text-warning")
            else:
                result.set_text(message)
                result.classes(replace="text-sm text-positive")

        def save() -> None:
            data = check_values()
            if data is None:
                return
            creds.save_credentials(data)
            dialog.close()
            ui.notify(t("share.setup.saved"), type="positive")
            if on_saved is not None:
                on_saved()

        with ui.row().classes("w-full justify-end gap-2"):
            ui.button(t("share.setup.test"), on_click=test).props("outline").mark("share-test")
            ui.button(t("share.setup.save"), on_click=save).mark("share-save")
            ui.button(t("share.close"), on_click=dialog.close).props("flat").mark("share-setup-close")
    dialog.open()
    return dialog


def _test_connection(data: dict[str, str]) -> tuple[str, str | None]:
    """Run the R2 test; returns ``(message, warning)``. A missing deletion rule is only a warning."""
    from samcloud.share.providers.cloudflare_r2 import CloudflareR2Provider

    days = int(export.load_share_config().get("expiry_days") or 15)
    provider = CloudflareR2Provider(data, expiry_days=days)
    provider.test_connection()
    status = provider.ensure_lifecycle(days)
    if status == "unreadable":  # the token cannot read rules: only an informational note
        return t("share.setup.lifecycle_unknown"), None
    if status == "missing":  # rules were readable and none deletes after <= 15 days
        return t("share.setup.ok_short"), t("share.setup.lifecycle_missing")
    return t("share.setup.ok", days=days), None


_URL = re.compile(r"(https?://[^\s<]+)")


def _inline(text: str) -> str:
    """Escape ``text``; backtick spans become <code>, URLs become links."""
    escaped = html.escape(text, quote=False)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    return _URL.sub(r'<a href="\1" target="_blank" rel="noopener noreferrer">\1</a>', escaped)


def guide_html() -> str:
    """The numbered Cloudflare R2 guide in the current UI language."""
    parts = [f"<h4><b>{_inline(t('share.guide.title'))}</b></h4>"]
    for number in range(1, 7):
        parts.append(f"<p><b>{number}. {_inline(t(f'share.guide.s{number}.title'))}</b></p><ol>")
        parts.extend(f"<li>{_inline(line)}</li>" for line in t(f"share.guide.s{number}.body").split("\n") if line)
        parts.append("</ol>")
    parts.append(f"<p><b>{_inline(t('share.guide.note'))}</b></p>")
    return "".join(parts)


def render_settings_card() -> None:
    """Small "Teilen / Cloudflare" section of the settings page: change or delete the R2 account."""
    with ui.card().classes("w-full").mark("share-settings-card"):
        ui.label(t("share.settings.title")).classes("text-lg font-medium")
        status = ui.label("").classes("text-sm").mark("share-settings-status")

        def refresh() -> None:
            stored = creds.load_credentials()
            if stored:
                status.set_text(t("share.settings.configured", bucket=stored["bucket"], account=stored["account_id"]))
            else:
                status.set_text(t("share.settings.not_configured"))
            delete_button.set_enabled(stored is not None)

        def remove() -> None:
            creds.delete_credentials()
            ui.notify(t("share.settings.deleted"))
            refresh()

        with ui.row().classes("gap-2"):
            ui.button(t("share.settings.edit"), on_click=lambda: open_setup_dialog(refresh)).props("outline").mark("share-settings-edit")
            delete_button = ui.button(t("share.settings.delete"), on_click=remove).props("outline color=negative").mark("share-settings-delete")
        refresh()


# ------------------------------------------------------------------------------------------------
# share dialog
# ------------------------------------------------------------------------------------------------

class ShareDialog:
    """Progress, result (QR + link) and management of the share link of one project."""

    def __init__(self, project_dir: Path, kind: ShareKind = POINTCLOUD, on_gone: Callable[[], Any] = lambda: None) -> None:
        self.project_dir = Path(project_dir)
        self.kind = kind
        self.on_gone = on_gone  # the link was deleted and the project has nothing to share any more
        self.dialog: ui.dialog | None = None
        self.body: ui.column | None = None
        self.timer: ui.timer | None = None
        self._view: tuple[Any, ...] | None = None
        self._bar: ui.linear_progress | None = None
        self._text: ui.label | None = None
        self.photos = kind is PROJECT  # "share photos (pixelated)" is on by default
        self.splat_sizes = {} if kind is POINTCLOUD else file_sizes(self.project_dir)
        self.splat_limit = max_file_bytes(provider_name()) if self.splat_sizes else None
        self.splats = self._preselected_splats()  # the files to share, empty = without the splat
        self._go: list[ui.button] = []  # the buttons that start a share
        self._photo_estimate: dict[str, Any] | None = None

    # opening -----------------------------------------------------------------------------------
    def open(self) -> None:
        with ui.dialog().props("persistent") as self.dialog, ui.card().classes("w-[34rem] max-w-full gap-3").mark("share-dialog"):
            ui.label(self._t("title")).classes("text-lg font-medium")
            self.body = ui.column().classes("w-full gap-2")
        self.dialog.on("hide", self._stop_timer)
        self.timer = ui.timer(1.0, self.poll)
        self.dialog.open()
        self.render()

    def close(self) -> None:
        self._stop_timer()
        if self.dialog is not None:
            self.dialog.close()

    def _stop_timer(self, *_: Any) -> None:
        if self.timer is not None:
            self.timer.cancel()

    def _t(self, key: str, **params: Any) -> str:
        """Translate a share key in the namespace for this kind, with point-cloud fallback."""
        fallback = t(f"share.{key}", **params)
        if self.kind is POINTCLOUD:
            return fallback
        return translate_or(f"share.{self.kind.name}.{key}", fallback, **params)

    # state -------------------------------------------------------------------------------------
    def _splat_fits(self, key: str) -> bool:
        return self.splat_limit is None or self.splat_sizes[key] <= self.splat_limit

    def _preselected_splats(self) -> list[str]:
        """With a link: what it holds, never more without being asked; a first share: the compact and the fine file."""
        fitting = [key for key in self.splat_sizes if self._splat_fits(key)]
        block = get_share(self.project_dir, kind=self.kind) if fitting else None
        before = (block or {}).get("splat")
        if isinstance(before, dict):
            wanted = shared_files(before)
        else:  # a project link without a splat stays without one
            wanted = () if block and self.kind is PROJECT else PRESELECTED
        chosen = [key for key in fitting if key in wanted]
        return chosen if chosen or block and self.kind is PROJECT else fitting[:1]

    def _state_key(self) -> tuple[Any, ...]:
        progress = share_manager.status(self.project_dir, kind=self.kind)
        block = get_share(self.project_dir, kind=self.kind)
        return (progress.get("state"), share_state(block), (block or {}).get("share_id"), progress.get("error"),
                progress.get("phase_index"), tuple(progress.get("phases_done") or ()))

    def _phase_keys(self, progress: dict[str, Any]) -> list[str]:
        return [str(key) for key in progress.get("phase_keys") or [key for key, _label, _weight in self.kind.phases]]

    def _phase_name(self, progress: dict[str, Any]) -> tuple[str, str]:
        """Return (translated phase name, German phase label) of the active phase."""
        label = str(progress.get("phase") or "")
        try:
            index = int(progress.get("phase_index", -1))
        except (TypeError, ValueError):
            index = -1
        keys = self._phase_keys(progress)
        if 0 <= index < len(keys):
            return self._t(f"phase_{keys[index]}"), label
        return label, label

    def _progress_text(self, progress: dict[str, Any]) -> str:
        name, label = self._phase_name(progress)
        message = str(progress.get("message") or "").strip()
        if label and message.startswith(label):
            message = message[len(label):].strip()
        if message in ("", label, name):
            message = ""
        elif current_language() != "de" and re.search(r"[^\W\d_]", re.sub(r"\b[kKMG]?B\b", "", message)):
            message = ""  # German free text is not shown in other UI languages
        percent = f"({float(progress.get('percent', 0)):.0f} %)"
        head = f"{name}: {message}" if message else name
        return f"{head} {percent}".strip()

    def poll(self) -> None:
        if self._state_key() != self._view:
            self.render()
            return
        progress = share_manager.status(self.project_dir, kind=self.kind)
        if progress.get("state") == "running" and self._bar is not None and self._text is not None:
            self._bar.set_value(float(progress.get("percent", 0)) / 100.0)
            self._text.set_text(self._progress_text(progress))

    def render(self) -> None:
        assert self.body is not None
        self.body.clear()
        self._go = []
        self._bar = self._text = None
        self._view = self._state_key()
        progress = share_manager.status(self.project_dir, kind=self.kind)
        block = get_share(self.project_dir, kind=self.kind)
        with self.body:
            if progress.get("state") == "running":
                self._render_running(progress)
            elif block is not None:
                if progress.get("state") == "error":
                    ui.label(str(progress.get("error") or self._t("error_unknown"))).classes("text-sm text-negative").mark("share-message")
                self._render_result(block, share_state(block))
            elif progress.get("state") == "error":
                self._render_message(str(progress.get("error") or self._t("error_unknown")), error=True)
            elif progress.get("state") == "cancelled":
                self._render_message(self._t("cancelled"))
            else:
                self._render_start()

    # views -------------------------------------------------------------------------------------
    def _footer(self, *buttons: tuple[str, Any, str]) -> None:
        with ui.row().classes("w-full justify-end gap-2"):
            for label, handler, marker in buttons:
                button = ui.button(label, on_click=handler).props("outline" if marker != "share-start" else "").mark(marker)
                if marker in ("share-start", "share-recreate"):
                    self._go.append(button)
            ui.button(self._t("close"), on_click=self.close).props("flat").mark("share-close")
        self._allow_start()

    def _allow_start(self) -> None:
        """A share of the splat alone needs at least one file."""
        for button in self._go:
            button.set_enabled(self.kind is not SPLAT or bool(self.splats))

    def _render_photo_choice(self) -> None:
        """Checkbox "share photos (pixelated)" with the number of images and the additional package size."""
        if self.kind is not PROJECT:
            return
        ui.checkbox(self._t("photos"), value=self.photos, on_change=lambda event: setattr(self, "photos", bool(event.value))).mark("share-photos")
        details = ui.label("").classes("text-xs sam-muted").mark("share-photos-info")

        def show() -> None:
            data = self._photo_estimate
            if data is None:
                details.set_text(self._t("photos_counting"))
            elif not data["selected"]:
                details.set_text(self._t("photos_none"))
            else:
                details.set_text(self._t("photos_info", selected=data["selected"], total=data["total"], size=data["size_mb"]))

        async def count() -> None:
            if self._photo_estimate is None:
                try:
                    self._photo_estimate = await run.io_bound(estimate, self.project_dir) or {"selected": 0}
                except Exception as error:  # noqa: BLE001 - the share itself still works
                    LOGGER.warning("share photos: estimate failed: %s", error)
                    self._photo_estimate = {"selected": 0}
            if not details.is_deleted:
                show()

        show()
        ui.timer(0.1, count, once=True)

    def _render_splat_choice(self) -> None:
        """One checkbox per splat file with its size, locked with the reason when the storage does not take it, and the sum."""
        if not self.splat_sizes:
            if self.kind is PROJECT and splat_outdated(self.project_dir):
                ui.label(t("share.splat.outdated")).classes("text-sm text-warning").mark("share-splat-outdated")
            return
        boxes: dict[str, ui.checkbox] = {}

        def update() -> None:
            self.splats = [key for key, box in boxes.items() if box.value]
            if self.splats:
                total.set_text(t("share.splat.total", size=max(1, round(sum(self.splat_sizes[key] for key in self.splats) / 1e6))))
            else:
                total.set_text(t("share.splat.without" if self.kind is PROJECT else "share.splat.none_chosen"))
            self._allow_start()

        ui.label(t("share.splat.include")).classes("text-sm font-medium").mark("share-splat")
        with ui.column().classes("w-full gap-0"):
            for key, size in self.splat_sizes.items():
                boxes[key] = ui.checkbox(_splat_label(key, size / 1e6), value=key in self.splats, on_change=update).mark(f"share-splat-{key}")
                if not self._splat_fits(key):
                    boxes[key].set_enabled(False)
                    ui.label(t("share.splat.file_too_large", limit=round(self.splat_limit / 1e6))).classes("text-xs text-warning q-pl-xl").mark(f"share-splat-{key}-locked")
        total = ui.label("").classes("text-sm").mark("share-splat-total")
        ui.label(t("share.splat.hint")).classes("text-xs sam-muted")
        meta = load_splat_meta(self.project_dir)
        if meta is not None:
            from samcloud.app.components.splat_section import licence_note  # imports this module

            licence_note(licence_of(self.project_dir, meta))
        update()

    def _render_choices(self) -> None:
        self._render_photo_choice()
        self._render_splat_choice()

    def _render_start(self) -> None:
        max_points = f"{int(export.load_share_config()['max_points']):,}".replace(",", "'")
        ui.label(self._t("intro", max_points=max_points)).classes("text-sm")
        self._render_choices()
        self._footer((self._t("start"), self.start, "share-start"))

    def _render_message(self, message: str, *, error: bool = False) -> None:
        ui.label(message).classes("text-sm text-negative" if error else "text-sm").mark("share-message")
        self._render_choices()
        self._footer((self._t("retry"), self.start, "share-start"))

    def _render_running(self, progress: dict[str, Any]) -> None:
        done = {str(key) for key in progress.get("phases_done") or []}  # phase keys; the active phase is included
        active = progress.get("phase_index", -1)
        keys = self._phase_keys(progress)
        for index, label in enumerate(progress.get("phases", [])):
            phase_key = keys[index] if index < len(keys) else ""
            text = self._t(f"phase_{phase_key}") if phase_key else str(label)
            if index == active:
                ui.label("• " + text).classes("text-sm font-bold")
            elif phase_key in done:
                ui.label("✓ " + text).classes("text-sm")
            else:
                ui.label("◦ " + text).classes("text-sm sam-muted")
        self._bar = ui.linear_progress(value=float(progress.get("percent", 0)) / 100.0, show_value=False).mark("share-progress")
        self._text = ui.label(self._progress_text(progress)).classes("text-sm").mark("share-progress-text")
        with ui.row().classes("w-full justify-end"):
            ui.button(self._t("cancel"), on_click=self.cancel).props("outline color=negative").mark("share-cancel")

    def _render_result(self, block: dict[str, Any], state: str) -> None:
        expired = state == "expired"
        if expired:
            ui.label(self._t("expired", date=_format_date(block.get("expires_at")))).classes("text-negative").mark("share-expired")
        else:
            qr = self.project_dir / self.kind.output_relative / "qr.png"
            if qr.is_file():
                encoded = base64.b64encode(qr.read_bytes()).decode("ascii")
                ui.image(f"data:image/png;base64,{encoded}").classes("w-64 h-64 self-center bg-white").mark("share-qr")
            ui.link(str(block["url"]), str(block["url"]), new_tab=True).classes("break-all text-sm").mark("share-link")
            if block.get("expires_at"):
                ui.label(self._t("valid_until", date=_format_date(block["expires_at"]))).classes("text-sm").mark("share-valid-until")
            ui.label(self._t("info", points=f"{int(block.get('points', 0)):,}".replace(",", "'"), size=block.get("size_mb", 0))).classes("text-xs sam-muted")
            if self.kind is PROJECT:
                labels = {view: self._t(f"view_{view}") for view in ("dxf", "pc", "ifc", "splat")}
                views = [labels[view] for view in block.get("views", []) if view in labels]
                if views:
                    details = self._t("views_line", views=" · ".join(views))
                    levels = block.get("levels", [])
                    if isinstance(levels, list) and len(levels) > 1:
                        details += f" · {self._t('levels', count=len(levels))}"
                    ui.label(details).classes("text-xs sam-muted").mark("share-project-views")
                photos = block.get("photos")
                if isinstance(photos, dict):
                    ui.label(self._t("photos_line", count=photos.get("included", 0))).classes("text-xs sam-muted").mark("share-photos-result")
                    if photos.get("withheld"):
                        ui.label(self._t("photos_withheld", count=photos["withheld"])).classes("text-xs text-warning").mark("share-photos-withheld")
            splat = block.get("splat")
            if isinstance(splat, dict):
                ui.label(" · ".join(_splat_label(key, size) for key, size in shared_files(splat).items())).classes("text-xs sam-muted").mark("share-splat-result")
                if splat.get("fallback"):
                    ui.label(t("share.splat.fallback")).classes("text-xs text-warning").mark("share-splat-fallback")
            with ui.row().classes("gap-2"):
                ui.button(self._t("copy"), on_click=lambda: self._copy(str(block["url"]))).props("outline dense").mark("share-copy")
                ui.button(self._t("save_png"), on_click=self._save_png).props("outline dense").mark("share-save-png")
                ui.button(self._t("open"), on_click=lambda: ui.navigate.to(str(block["url"]), new_tab=True)).props("outline dense").mark("share-open")
        available = self.kind.available(self.project_dir, None)
        if available:
            self._render_choices()
        else:
            if self.kind is SPLAT and splat_outdated(self.project_dir):
                ui.label(t("share.splat.outdated")).classes("text-sm text-warning").mark("share-splat-outdated")
            ui.label(t("share.source_gone")).classes("text-sm text-warning").mark("share-source-gone")
        buttons: list[tuple[str, Any, str]] = []
        if not expired and block.get("expires_at"):
            buttons.append((self._t("extend"), self.extend, "share-extend"))
        if available:
            buttons.append((self._t("recreate"), self.recreate, "share-recreate"))
        buttons.append((self._t("delete"), self.delete, "share-delete"))
        self._footer(*buttons)

    # actions -----------------------------------------------------------------------------------
    def start(self) -> None:
        """Ask for the privacy confirmation once per project, then start the job."""
        settings = ProjectManager().load(self.project_dir).get("settings", {})
        if all(settings.get(key) for key in self._confirmation_keys()):
            self._launch()
            return
        with ui.dialog() as confirm, ui.card().mark("share-confirm"):
            ui.label(self._t("confirm")).classes("text-sm")
            if self.photos:
                ui.label(self._t("confirm_photos")).classes("text-sm").mark("share-confirm-photos")
            if self.kind is PROJECT and self.splats:
                ui.label(t("share.splat.confirm")).classes("text-sm").mark("share-confirm-splat")
            with ui.row().classes("justify-end w-full gap-2"):
                ui.button(self._t("confirm_no"), on_click=confirm.close).props("flat").mark("share-confirm-no")
                ui.button(self._t("confirm_yes"), on_click=lambda: self._confirmed(confirm)).mark("share-confirm-yes")
        confirm.open()

    def _confirmation_keys(self) -> list[str]:
        """Photos and splat need their own consent: an earlier confirmation was given for a package without them."""
        if self.kind is POINTCLOUD:
            return ["share_confirmed"]
        if self.kind is SPLAT:
            return ["splat_share_confirmed"]
        return ["project_share_confirmed", *(["project_share_photos_confirmed"] if self.photos else []),
                *(["project_share_splat_confirmed"] if self.splats else [])]

    def _confirmed(self, confirm: ui.dialog) -> None:
        manager = ProjectManager()
        project = manager.load(self.project_dir)
        for key in self._confirmation_keys():
            project.setdefault("settings", {})[key] = True
        manager.save(self.project_dir, project)
        confirm.close()
        self._launch()

    def _launch(self) -> None:
        try:
            share_manager.start(self.project_dir, kind=self.kind, **({"photos": True} if self.photos else {}),
                                **({"splat": list(self.splats)} if self.splats else {}))
        except Exception as error:  # e.g. missing credentials: show it, never hang
            LOGGER.warning("share start failed: %s", error)
            ui.notify(str(error), type="negative")
        self.render()

    def cancel(self) -> None:
        share_manager.cancel(self.project_dir, kind=self.kind)
        ui.notify(self._t("cancelling"))

    async def extend(self) -> None:
        try:
            block = await run.io_bound(extend_share, self.project_dir, kind=self.kind)
        except ProviderError as error:
            ui.notify(str(error), type="negative")
            return
        ui.notify(self._t("extended", date=_format_date(block.get("expires_at"))), type="positive")
        self.render()

    def recreate(self) -> None:
        if self.photos or self.splats:
            self.start()  # asks once more when photos or the splat are new in this share
        else:
            self._launch()

    async def delete(self) -> None:
        try:
            await run.io_bound(delete_share, self.project_dir, kind=self.kind)
        except ProviderError as error:
            ui.notify(str(error), type="negative")
            return
        ui.notify(self._t("deleted"))
        if self.kind.available(self.project_dir, None):
            self.render()
        else:
            self.close()
            self.on_gone()

    def _copy(self, url: str) -> None:
        ui.run_javascript(f"navigator.clipboard.writeText({url!r})")
        ui.notify(self._t("copied"))

    def _save_png(self) -> None:
        qr = self.project_dir / self.kind.output_relative / "qr.png"
        if qr.is_file():
            ui.download(qr.read_bytes(), "samcloud-share-qr.png")


# ------------------------------------------------------------------------------------------------
# button
# ------------------------------------------------------------------------------------------------

def _open_on_click(button: ui.button, project_dir: Path, kind: ShareKind) -> None:
    """The click opens the share dialog of ``kind``, after the Cloudflare setup when that is still missing."""

    def open_share() -> None:
        ShareDialog(project_dir, kind=kind, on_gone=button.delete).open()

    button.on_click(lambda: open_setup_dialog(open_share) if needs_credentials() else open_share())


def _has_link(project_dir: Path, kind: ShareKind) -> bool:
    """A link exists or is being made: it must stay reachable in the app even when its data is gone or switched off."""
    return get_share(project_dir, kind=kind) is not None or share_manager.status(project_dir, kind=kind).get("state") == "running"


def render_share_button(project_dir: Path | None, project: dict[str, Any] | None) -> ui.button | None:
    """"Teilen (QR)" button: disabled with a tooltip until the point cloud is finished; opens setup or share dialog."""
    if project_dir is None:
        return None
    available = share_available(project_dir, project) or _has_link(project_dir, POINTCLOUD)
    button = ui.button(t("share.button"), icon="qr_code_2").props("outline dense no-caps").mark("share-button")
    if not available:
        button.props("disable")
        with button:
            ui.tooltip(t("share.unavailable_scan" if is_scan(project) else "share.unavailable"))
        return button
    _open_on_click(button, project_dir, POINTCLOUD)
    return button


def render_project_share_button(project_dir: Path | None, project: dict[str, Any] | None) -> ui.button | None:
    """Render the complete-project QR sharing button when all project views are available or a link exists."""
    if project_dir is None or not (project_share_available(project_dir, project) or _has_link(project_dir, PROJECT)):
        return None
    button = ui.button(t("share.project.button"), icon="qr_code_2").props("outline dense no-caps").classes("w-full q-mt-sm").mark("project-share-button")
    _open_on_click(button, project_dir, PROJECT)
    return button


def render_splat_share_button(project_dir: Path | None, project: dict[str, Any] | None = None) -> ui.button | None:
    """"Teilen (QR)" of the splat section: shares the splat alone; nothing without a finished splat or an existing link."""
    if project_dir is None or not (splat_share_available(project_dir, project) or _has_link(project_dir, SPLAT)):
        return None
    button = ui.button(t("share.button"), icon="qr_code_2").props("outline dense no-caps").mark("splat-share-button")
    _open_on_click(button, project_dir, SPLAT)
    return button
