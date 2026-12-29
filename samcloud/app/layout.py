# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Shared page frame and navigation."""

from collections.abc import Callable
from pathlib import Path

from nicegui import ui

from samcloud.acquisition.scan import is_scan
from samcloud.app.i18n import t
from samcloud.core.licence_status import licence_status


# (translation key, path, icon); labels are translated when the page is rendered.
_NAVIGATION = (
    ("nav.overview", "/", "home"),
    ("nav.projects", "/projects", "folder"),
    ("nav.sparse", "/sparse", "hub"),
    ("nav.control_points", "/control-points", "my_location"),
    ("nav.targets", "/targets", "qr_code_2"),
    ("nav.dense", "/dense", "view_in_ar"),
    ("nav.splat", "/splat", "blur_on"),
    ("nav.dxf", "/dxf", "architecture"),
    ("nav.settings", "/settings", "tune"),
)

# Entries that open like a folder: path of the entry -> its views (translation key, path, icon).
_NAVIGATION_CHILDREN = {
    "/dxf": (
        ("nav.dxf_plan", "/dxf/plan", "map"),
        ("nav.dxf_ifc", "/dxf/ifc", "apartment"),
    ),
}

_PROJECT_PAGES = {"/sparse", "/control-points", "/dense", "/splat", "/dxf"}

# Pages a laser scan does not need: it is measured and registered already.
_NOT_FOR_SCANS = {"/sparse", "/control-points"}
_REDIRECT_SECONDS = 5.0
_LICENCE_SECONDS = 3.0  # between two looks at the licence status of the open project

_TECHNOLOGIES = ("COLMAP", "SAM3", "FlurSeg", "MoGe-2")


def _visible_navigation(project_open: bool, project_directory: Path | str | None = None, *,
                        scan: bool = False) -> list[tuple[str, str, str]]:
    """Hide project-specific pages until a project is open; returns (translated label, path, icon).

    FlurSeg projects deliver point clouds only, so their navigation has no DXF/IFC entry at all; the Gaussian splat
    appears only where it is switched on. A laser scan has no sparse cloud and no control-point page."""
    from samcloud.app.processing import project_uses_flurseg
    from samcloud.app.splat_jobs import splat_visible

    hidden = set(_NOT_FOR_SCANS) if scan else set()
    if project_open and project_uses_flurseg(project_directory):
        hidden.add("/dxf")
    if not splat_visible(project_directory):
        hidden.add("/splat")
    return [
        (t(key), path, icon)
        for key, path, icon in _NAVIGATION
        if (project_open or path not in _PROJECT_PAGES) and path not in hidden
    ]


def _tech_footer_html() -> str:
    """Technology names for the sidebar footer (proper names, never translated)."""
    separator = '<span class="sam-tech-sep">|</span>'
    return separator.join(f'<span class="sam-tech">{name}</span>' for name in _TECHNOLOGIES)


def _open_licence_status() -> dict | None:
    """Licence status of the project that is open now, None without one."""
    from samcloud.app.state import state

    try:
        project = state.active_project()
        return None if project is None else licence_status(state.active_project_directory, project)
    except Exception:  # noqa: BLE001 - an unreadable or just deleted project must not break the page frame
        return None


def _render_licence() -> None:
    """Small line above the technologies: may the results of the open project be used commercially. The tooltip and the
    accessible name hold the full reason; a narrow sidebar shows only the symbol. Follows the project and its runs."""
    shown = _open_licence_status()

    @ui.refreshable
    def line() -> None:
        if shown is None:
            return
        allowed = shown["commercial"]
        if allowed:
            full = f"{t('home.licence.commercial')}. {t('home.licence.commercial_hint')}"
        else:
            reasons = "; ".join(t(f"home.licence.reason.{reason}") for reason in shown["reasons"])
            full = f"{t('home.licence.not_commercial')} – {reasons}"
        with ui.element("div").classes("sam-licence" if allowed else "sam-licence sam-licence-warning").props(
                "tabindex=0 role=note").mark("licence-status") as element:
            element.props["aria-label"] = full
            ui.icon("check" if allowed else "warning").props("aria-hidden=true")
            ui.label(t("home.licence.commercial_short" if allowed else "home.licence.not_commercial_short")).classes(
                "sam-licence-text").props("aria-hidden=true")
            tip = ui.tooltip(full).props('anchor="top middle" self="bottom middle" max-width=280px')
        element.on("focus", lambda: tip.run_method("show"))
        element.on("blur", lambda: tip.run_method("hide"))

    def follow() -> None:
        nonlocal shown
        current = _open_licence_status()
        if current != shown:
            shown = current
            line.refresh()

    line()
    ui.timer(_LICENCE_SECONDS, follow)


def _navigation_disabled_reason(path: str, project_directory: Path | None) -> str | None:
    """Return a tooltip explaining why a navigation entry is not usable yet, or None when it is usable."""
    if path == "/dxf":
        from samcloud.app.dxf_controller import dxf_unavailable_reason

        return dxf_unavailable_reason(project_directory)
    return None


def _render_not_for_scans() -> None:
    """An old link or bookmark led a laser scan project to a page it does not have: say so, then show the overview."""
    with ui.card().classes("w-full items-start gap-3").mark("not-for-scans"):
        ui.label(t("home.scan.not_needed_page"))
        ui.button(t("home.scan.to_overview"), icon="home", on_click=lambda: ui.navigate.to("/")).classes("sam-button-primary")
    ui.timer(_REDIRECT_SECONDS, lambda: ui.navigate.to("/"), once=True)


def _nav_marker(path: str) -> str:
    return f"nav-{path.strip('/').replace('/', '-') or 'overview'}"


def _nav_button(label: str, path: str, icon: str, *, active: bool) -> ui.button:
    button = ui.button(label, icon=icon, on_click=lambda: ui.navigate.to(path)).props("flat no-caps").mark(_nav_marker(path))
    button.classes("sam-nav sam-nav-active" if active else "sam-nav")
    if active:
        button.props("aria-current=page")
    return button


def _nav_folder(label: str, path: str, icon: str, current_path: str) -> None:
    """Entry that opens and closes like a folder; open and highlighted while one of its views is shown."""
    children = _NAVIGATION_CHILDREN[path]
    active = any(child_path == current_path for _, child_path, _ in children)
    folder = ui.button(label, icon=icon, on_click=lambda: show(not group.visible)).props("flat no-caps")
    folder.classes("sam-nav sam-nav-folder sam-nav-folder-active" if active else "sam-nav sam-nav-folder").mark(_nav_marker(path))
    with ui.element("div").classes("sam-nav-children").props("role=group").mark(f"{_nav_marker(path)}-children") as group:
        group.props["aria-label"] = label
        for key, child_path, child_icon in children:
            _nav_button(t(key), child_path, child_icon, active=child_path == current_path).classes("sam-nav-child")

    def show(is_open: bool) -> None:
        group.set_visibility(is_open)
        folder.props(f"aria-expanded={str(is_open).lower()} icon-right={'expand_less' if is_open else 'expand_more'}")

    folder.props(f"aria-controls={group.html_id}")
    show(active)


_STYLE = """
<style>
:root { --sam-bg:#09131d; --sam-panel:#0e1c28; --sam-line:#20394b; --sam-line-soft:rgba(113,154,181,.18); --sam-text:#eaf2f8; --sam-muted:#96aabe; --sam-accent:#26b7ef; --sam-success:#4bc692; }
body { background:var(--sam-bg)!important; color:var(--sam-text); }
.sam-shell { min-height:100vh; width:100%; background:var(--sam-bg); color:var(--sam-text); }
.sam-sidebar { width:260px; min-width:260px; min-height:100vh; padding:30px 16px 22px; border-right:1px solid var(--sam-line); background:linear-gradient(180deg,#0a1824 0%,#0a1520 100%); }
.sam-wordmark { margin:0 14px 38px; display:flex; align-items:center; gap:10px; font-size:32px; line-height:1; letter-spacing:-1.4px; color:var(--sam-text); }.sam-wordmark-logo { width:34px; height:34px; flex:none; object-fit:contain; }.sam-wordmark strong { color:var(--sam-accent); font-weight:800; }
.sam-nav { width:100%; min-height:52px; padding:0 14px; margin:3px 0; justify-content:flex-start; color:#d5e1eb!important; border-radius:8px; font-size:15px; }.sam-nav .q-icon { margin-right:13px; font-size:21px; color:#a8bfd1; }.sam-nav:hover { background:rgba(55,137,182,.14); }
.sam-nav-active { color:#effbff!important; background:rgba(36,150,207,.22); border-left:3px solid var(--sam-accent); border-radius:0 8px 8px 0; padding-left:11px; }.sam-nav-active .q-icon { color:var(--sam-accent); }
.sam-nav-folder-active, .sam-nav-folder-active .q-icon { color:var(--sam-accent)!important; }.sam-nav-folder .on-right { margin:0 0 0 8px; }.sam-nav-children { width:100%; }.sam-nav-child { min-height:44px; padding-left:34px; }.sam-nav-child.sam-nav-active { padding-left:31px; }
.sam-nav-slot { width:100%; }.sam-nav-disabled { opacity:.42!important; cursor:not-allowed!important; }.sam-nav-disabled:hover { background:transparent; }
.sam-sidebar-end { width:100%; margin-top:auto; padding-top:24px; }.sam-licence { display:flex; align-items:flex-start; gap:5px; width:fit-content; max-width:calc(100% - 22px); margin:0 11px 8px; border-radius:3px; color:#7890a5; font-size:10px; letter-spacing:.5px; line-height:1.5; }.sam-licence .q-icon { flex:none; font-size:13px; line-height:15px; }.sam-licence-text { min-width:0; overflow-wrap:anywhere; }.sam-licence-warning { color:#f2c037; }.sam-licence:focus-visible { outline:2px solid var(--sam-accent); outline-offset:3px; }
.sam-sidebar-footer { margin:0 11px; color:#7890a5; font-size:10px; letter-spacing:1.5px; display:flex; flex-wrap:wrap; align-items:center; gap:4px 6px; line-height:1.5; }.sam-tech { white-space:nowrap; }.sam-tech-sep { opacity:.55; }
.sam-main { min-width:0; flex:1 1 auto; }.sam-topbar { height:32px; border-bottom:1px solid var(--sam-line-soft); }.sam-page { width:min(1220px,100%); margin:0 auto; padding:46px clamp(22px,4vw,58px) 64px; }
.sam-page-wide { width:100%; max-width:none; padding:18px clamp(12px,1.6vw,26px) 24px; }.sam-page-wide .sam-page-title { margin:0 0 10px; font-size:clamp(24px,2.2vw,32px); }
.sam-page-title { margin:0 0 31px; font-size:clamp(30px,3vw,42px); font-weight:650; letter-spacing:-.8px; line-height:1.12; color:var(--sam-text); }.sam-section-title { color:var(--sam-text); font-size:20px; font-weight:600; letter-spacing:-.2px; }.sam-muted { color:var(--sam-muted); }
.sam-surface, .q-card { background:var(--sam-panel)!important; border:1px solid var(--sam-line)!important; border-radius:9px!important; box-shadow:none!important; color:var(--sam-text); }
.sam-dropzone { min-height:390px; padding:42px 30px; border:1px dashed #47718a; border-radius:9px; background:radial-gradient(circle at 50% 25%,rgba(24,93,126,.14),transparent 45%),#0c1924; }.sam-dropzone .q-icon { color:#c2d7e6; font-size:64px; }.sam-dropzone-title { margin-top:18px; font-size:21px; font-weight:520; color:var(--sam-text); }
.sam-dropzone .sam-stop-run { font-size:14px; height:30px; min-height:30px; margin:10px 0; }
.sam-dropzone .sam-stop-run:not(.hidden) ~ .q-linear-progress { margin-top:0; }
.sam-dropzone :is(.sam-stop-run, .sam-limit-wait-stop, .sam-show-explorer) .q-icon { font-size:18px; color:inherit; }
.sam-button-primary { background:var(--sam-accent)!important; color:#06202f!important; min-height:46px; padding:0 18px; font-weight:700; border-radius:7px; }.sam-button-secondary { color:#8cdbfa!important; border-color:var(--sam-accent)!important; min-height:46px; padding:0 18px; border-radius:7px; }
.sam-workflow { padding:25px 22px; }.sam-workflow-title { margin-bottom:16px; color:var(--sam-text); font-size:19px; font-weight:600; }.sam-workflow-step { position:relative; min-height:66px; padding:10px 0 10px 50px; color:#c9d8e4; }.sam-workflow-step:not(:last-child)::before { content:''; position:absolute; left:17px; top:43px; height:28px; border-left:1px dashed #537189; }
.sam-step-number { position:absolute; left:0; top:7px; width:35px; height:35px; display:grid; place-items:center; border:1px solid #5f7a90; border-radius:50%; color:#d9e9f4; font-size:13px; }.sam-workflow-step.is-active { margin:0 -8px; padding-left:58px; border:1px solid #24719b; border-radius:7px; background:rgba(24,105,150,.14); }.sam-workflow-step.is-active .sam-step-number { left:8px; border-color:var(--sam-accent); background:var(--sam-accent); color:#06202f; }.sam-workflow-step.is-complete .sam-step-number { border-color:var(--sam-success); color:var(--sam-success); }
.sam-step-label { display:block; font-size:15px; }.sam-step-status { display:block; margin-top:3px; color:var(--sam-muted); font-size:12px; text-transform:capitalize; }
.sam-recent { margin-top:22px; padding:20px 22px 10px; }.sam-recent-head { padding-bottom:16px; border-bottom:1px solid var(--sam-line); }.sam-project-row { padding:16px 2px; border-bottom:1px solid var(--sam-line-soft); }.sam-project-row:last-child { border-bottom:0; }.sam-project-name { max-width:100%; color:var(--sam-text); font-weight:600; overflow-wrap:anywhere; }.sam-project-path { max-width:100%; color:var(--sam-muted); font-size:13px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }.sam-empty-row { padding:22px 2px; color:var(--sam-muted); }
.q-field__label,.q-field__native,.q-field__input,.q-select__dropdown-icon,.q-select .q-field__native span,.q-menu .q-item { color:var(--sam-text)!important; }.q-menu { background:var(--sam-panel)!important; color:var(--sam-text)!important; }.q-field--outlined .q-field__control:before { border-color:#456176!important; }.q-field--outlined .q-field__control:hover:before { border-color:var(--sam-accent)!important; }.q-toggle__label,.q-checkbox__label,.q-radio__label { color:var(--sam-text); }.q-btn { text-transform:none; letter-spacing:0; }
@media (max-width:820px) { .sam-sidebar { width:58px; min-width:58px; padding:24px 5px; }.sam-wordmark { margin:0 0 32px; justify-content:center; }.sam-wordmark-text { display:none; }.sam-nav { min-width:48px; padding:0; justify-content:center; font-size:0; }.sam-nav .q-btn__content { font-size:0; }.sam-nav .q-icon { margin:0; font-size:21px!important; }.sam-nav-active,.sam-nav-child,.sam-nav-child.sam-nav-active { padding-left:0; }.sam-nav-active { border-left-width:2px; }.sam-nav-folder .on-right { display:none; }.sam-sidebar-footer,.sam-licence-text { display:none; }.sam-licence { justify-content:center; width:auto; max-width:none; margin:0; padding:6px 0; }.sam-licence .q-icon { font-size:18px; line-height:18px; }.sam-page { padding:30px 18px 48px; }.sam-page-title { font-size:29px; }.sam-dropzone { min-height:320px; } }
@media (max-width:600px) { .sam-project-row { flex-wrap:wrap!important; row-gap:6px; }.sam-project-row > .sam-project-text { flex:1 1 calc(100% - 48px)!important; }.sam-project-path { white-space:normal; overflow-wrap:anywhere; }.sam-project-row > .sam-project-date { margin-left:46px; }.sam-project-row > .q-btn { margin-left:auto; } }
</style>
"""


def render_page(
    title: str,
    content: Callable[[], None],
    *,
    current_path: str,
    wide: bool = False,
) -> None:
    """Render the common navigation shell around a page's functional content."""
    from samcloud.app.state import state

    project = state.active_project() if state.active_project_directory is not None else None
    project_open = project is not None
    scan = is_scan(project)
    if scan and current_path in _NOT_FOR_SCANS:
        content = _render_not_for_scans
    ui.add_head_html(_STYLE)
    ui.colors(primary="#26b7ef", positive="#4bc692", negative="#ef6b73")
    ui.dark_mode(value=True)
    with ui.element("div").classes("sam-shell row no-wrap"):
        with ui.element("aside").classes("sam-sidebar column"):
            ui.html('<div class="sam-wordmark"><img class="sam-wordmark-logo" src="/assets-static/samcloud-logo-96.png" alt="SAMcloud logo"><span class="sam-wordmark-text"><strong>SAM</strong>cloud</span></div>')
            project_directory = state.active_project_directory if project_open else None
            for label, path, icon in _visible_navigation(project_open, project_directory, scan=scan):
                reason = _navigation_disabled_reason(path, project_directory)
                if reason is None and path in _NAVIGATION_CHILDREN:
                    _nav_folder(label, path, icon, current_path)
                    continue
                if reason is None:
                    _nav_button(label, path, icon, active=path == current_path)
                    continue
                # A disabled q-btn swallows hover events, so the tooltip lives on a wrapping slot.
                with ui.element("div").classes("sam-nav-slot") as slot:
                    ui.button(label, icon=icon).props("flat no-caps disable").classes("sam-nav sam-nav-disabled").mark(_nav_marker(path))
                slot.tooltip(reason)
            with ui.element("div").classes("sam-sidebar-end"):
                _render_licence()
                # The html element itself is the footer div, so the spans are direct flex items.
                ui.html(_tech_footer_html(), tag="div").classes("sam-sidebar-footer").mark("sidebar-tech")
        with ui.element("main").classes("sam-main"):
            ui.element("div").classes("sam-topbar")
            with ui.element("section").classes("sam-page sam-page-wide" if wide else "sam-page"):
                ui.label(title).classes("sam-page-title")
                content()
