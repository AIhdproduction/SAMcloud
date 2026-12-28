# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""DXF/IFC pages: ``/dxf/plan`` (2D plan, advanced steps) and ``/dxf/ifc`` (3D viewer) of the same model.

Both views share the cards compute, export, AI review and assistant (``DxfPage.build_results``) and the per-project
:class:`PageState` (storey, IFC source, export queue), so a switch keeps the storey and running exports go on.

Nothing heavy runs automatically: every preview, alignment, level detection, generation and export
is started by an explicit button through DxfPageController.start_job. Settings only mark caches stale.
Accept / undo in the AI assistant card (also an explicit click) updates the DXF and the IFC on its own: the export
steps on the cached plan, or "Compute everything" for the level when no cached plan exists.  On drone projects (the
environment chain) it runs the fast environment job of the outdoor domain (``env:scene,export,qa:cad_only``) and then
reloads the shown view in place; there the assistant picks and colours in the SVG preview.  Manual steps that change the
plan or one export bring the other export up to date as well (``DxfPage.follow_up_exports``).
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable

from nicegui import app, run, ui
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, RedirectResponse

from samcloud.app.dxf_controller import (
    LAYER_MODES,
    MODEL_PROFILES,
    DxfPageController,
    dxf_unavailable_reason,
)
from samcloud.app.dxf_review_canvas import (
    DxfReviewCanvas,
    background_url,
    level_key,
    ortho_preview_url,
    payload_url,
)
from samcloud.app.dxf_side_canvas import DxfSideCanvas
from samcloud.app.dxf_side_view import encode_png_data_url, render_side_view
from samcloud.app import export_queue, splat_jobs
from samcloud.app.export_queue import (
    VIEW_IFC,
    VIEW_PLAN,
    action_label as _action_label,
    job_state_label,
    page_state_for,
    parse_env_action,
)
from samcloud.app.components.limit_wait import limit_wait_notice
from samcloud.app.i18n import t, translate_or
from samcloud.app.ifc_viewer import (
    IfcViewer,
    element_display_name,
    load_ifc_assets,
    model_url,
)
from samcloud.app.layout import render_page
from samcloud.app.state import state
from samcloud.bim import ui_data as bim_ui_data
from samcloud.drone import dxf_preview, env_job
from samcloud.dxf.job_runner import DxfJobRunner
from samcloud.dxf.storey_files import latest_folder

LOGGER = logging.getLogger(__name__)

ENV_ASSISTANT_ACTION = "env:scene,export,qa:cad_only"
"""Fallback when the outdoor domain cannot name its export action."""


_STEP_NAME_KEYS: dict[str, str] = {
    "Build orthophoto": "dxf.stage.step_names.ortho",
    "Segment orthophoto": "dxf.stage.step_names.segment",
    "Generate clean plan": "dxf.stage.step_names.clean_plan",
    "Refine openings": "dxf.stage.step_names.refine_openings",
    "AI review": "dxf.stage.step_names.ai_review",
    "Export DXF": "dxf.stage.step_names.export",
    "Export IFC": "dxf.stage.step_names.export_ifc",
}
_STEP_STATE_KEYS: dict[str, str] = {
    "starting": "dxf.stage.states.starting",
    "complete": "dxf.stage.states.complete",
    "skipped (up to date)": "dxf.stage.states.skipped",
}
_STAGE_PATTERN = re.compile(r"^Step (\d+)/(\d+): (.+?) – (.*)$")


_INNER_STAGE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), key)
    for pattern, key in (
        (r"^Selecting photographs$", "dxf.stage.inner.selecting_photos"),
        (r"^Detecting windows and doors$", "dxf.stage.inner.detecting_openings"),
        (
            r"^Detecting openings from points$",
            "dxf.stage.inner.detecting_openings_points",
        ),
        (r"^Refined openings are up to date$", "dxf.stage.inner.refine_up_to_date"),
        (
            r"^Refined (?P<count>\d+) openings \((?P<mode>[^)]*)\)$",
            "dxf.stage.inner.refined",
        ),
        (r"^Reading points (?P<amount>[\d.]+) M$", "dxf.stage.inner.reading_points"),
        (
            r"^Scoring photographs (?P<index>\d+)/(?P<total>\d+)$",
            "dxf.stage.inner.scoring_photos",
        ),
        (
            r"^Voting photographs (?P<index>\d+)/(?P<total>\d+)$",
            "dxf.stage.inner.voting_photos",
        ),
        (
            r"^Plan already contains the refined openings$",
            "dxf.stage.inner.plan_has_openings",
        ),
        (
            r"^(?:AI (?:review: )?)?[Cc]hecking object (?P<index>\d+)/(?P<total>\d+)\b.*$",
            "ai_review.progress_object",
        ),
        (
            r"^KI prüft Objekt (?P<index>\d+)/(?P<total>\d+)\b.*$",
            "ai_review.progress_object",
        ),
        (
            r"^(?:[Oo]bje[ck]t|[Ee]lement) (?P<index>\d+)/(?P<total>\d+)\b.*$",
            "ai_review.progress_object",
        ),
        (r"^batch (?P<index>\d+)/(?P<total>\d+)$", "ai_review.progress_batch"),
        (r"^final check$", "ai_review.progress_final"),
        (r"^waiting for the Claude usage limit until (?P<time>\d\d:\d\d)$", "ai_review.progress_waiting"),
    )
)


def _inner_stage_label(stage: str) -> str:
    """Translate the inner stage texts of the opening refinement; unknown texts stay as they are."""
    for pattern, key in _INNER_STAGE_PATTERNS:
        match = pattern.match(stage)
        if match is not None:
            return t(key, **match.groupdict())
    return stage


def _stage_label(stage: str) -> str:
    """Translate the combined workflow stage ("Step 4/7: Refine openings - starting"); other stages stay as they are."""
    match = _STAGE_PATTERN.match(stage)
    if match is None:
        return _inner_stage_label(stage)
    index, total, name, state = match.groups()
    name_key = _STEP_NAME_KEYS.get(name)
    state_key = _STEP_STATE_KEYS.get(state)
    return t(
        "dxf.stage.step",
        index=index,
        total=total,
        name=t(name_key) if name_key else name,
        stage=t(state_key) if state_key else _inner_stage_label(state),
    )





def _cache_status_label(status: str) -> str:
    """Translated cache freshness (missing / ok / stale)."""
    return translate_or(f"dxf.cache_status.{status}", status)


def _mode_label(mode: str) -> str:
    """Translated project mode value (indoor / outdoor)."""
    return translate_or(f"dxf.mode_value.{mode}", mode)


_RUNNERS: dict[Path, DxfJobRunner] = {}

_STYLE = """
<style>
.sam-dxf-banner { padding:10px 14px; border-radius:7px; font-size:14px; }
.sam-dxf-banner.is-warning { background:rgba(255,183,77,.13); border:1px solid #a8752b; color:#ffd59a; }
.sam-dxf-banner.is-error { background:rgba(239,107,115,.13); border:1px solid #9b3c43; color:#ffc2c6; }
.sam-dxf-banner.is-info { background:rgba(38,183,239,.10); border:1px solid #24719b; color:#bfe9fb; }
.sam-dxf-swatch { width:14px; height:14px; border-radius:3px; border:1px solid rgba(255,255,255,.35); flex:none; }
.sam-result-fullscreen { position:fixed!important; inset:0; z-index:6000; background:var(--sam-bg); padding:12px; width:100vw!important; height:100vh!important; }
.sam-result-fullscreen .sam-result-canvas-box { height:100%!important; }
.sam-result-fullscreen .sam-result-side { overflow-y:auto; overflow-x:hidden; min-width:0; max-height:100%; flex:none; }
.sam-result-side .q-checkbox__label { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; min-width:0; }
.q-slider.q-slider--disabled, .q-slider.disabled { opacity:.38!important; cursor:not-allowed!important; filter:grayscale(1); }
.sam-dxfp { position:relative; overflow:hidden; cursor:grab; touch-action:none; border-radius:6px; }
.sam-dxfp.is-dragging { cursor:grabbing; }
.sam-dxfp-stage { position:absolute; left:0; top:0; width:100%; height:100%; transform-origin:0 0; }
.sam-dxfp-svgbox { position:absolute; inset:0; }
.sam-dxfp-svgbox canvas { width:100%; height:100%; display:block; user-select:none; }
.sam-dxfp-stage img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; pointer-events:none; user-select:none; }
.sam-dxf-log { max-height:220px; overflow:auto; white-space:pre-wrap; font-family:monospace; font-size:11px; color:#c9d8e4; background:#050b12; border:1px solid #20394b; border-radius:6px; padding:8px; }
</style>
"""


_PREVIEW_SCRIPT = (
    "<script>"
    + (Path(__file__).resolve().parents[1] / "dxf_preview_svg.js").read_text(
        encoding="utf-8"
    )
    + "</script>"
)
"""Zoom, pan and layers for the DXF canvas and the PNG fallback."""

PREVIEW_ROUTE = "/api/dxf-preview"
_PREVIEW_RENDERING: set[Path] = set()
"""Preview PNGs currently being rendered (one render per file at a time)."""


@app.get(PREVIEW_ROUTE + "/{name}")
def dxf_preview_file(name: str, v: str | None = None):
    """Serve ``preview.svg``/``preview.png`` or a layer image of the active outdoor project's DXF preview; never renders."""
    project_directory = state.active_project_directory
    if project_directory is None:
        return JSONResponse({"error": "no project"}, status_code=404)
    export_dir = (Path(project_directory) / "products" / "dxf" / "export").resolve()
    top_level = name in (dxf_preview.PREVIEW_NAME, dxf_preview.SVG_NAME)
    path = export_dir / name if top_level else export_dir / dxf_preview.LAYER_DIR / name
    try:
        path = path.resolve()
        path.relative_to(export_dir)
    except (OSError, ValueError):
        return JSONResponse({"error": "invalid"}, status_code=400)
    if path.suffix not in (".png", ".svg") or not path.is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    media_type = "image/svg+xml" if path.suffix == ".svg" else "image/png"
    return FileResponse(
        path, media_type=media_type, headers={"Cache-Control": "no-cache"}
    )


def _preview_js(code: str, element: Any = None) -> None:
    """JavaScript of the DXF preview's assistant layer (one place, so tests can record the calls).

    With ``element`` it goes to that element's client: the panel also updates the overlay after an awaited assistant
    turn, when the slot of the clicked button may already be gone."""
    if element is not None:
        element.client.run_javascript(code)
    else:
        ui.run_javascript(code)


class DxfPreviewView:
    """The outdoor DXF preview as the AI assistant panel sees it (:meth:`AssistantPanel.attach_preview`).

    Overlays arrive in LV95 (``set_overlay``) and are drawn by ``samDxfpOverlay`` above the SVG; the page keeps the last
    items so a rebuilt viewer (new SVG after an export) shows them again.  Clicks come from ``DxfPage.on_dxfp_pick``."""

    def __init__(self, page: "DxfPage") -> None:
        self.page = page
        self.selection: list[dict[str, Any]] = []
        self.preview: list[dict[str, Any]] = []

    @property
    def is_deleted(self) -> bool:
        card = getattr(self.page, "dxfp_card", None)
        return card is None or card.is_deleted

    def set_overlay(
        self,
        *,
        selection: list[dict[str, Any]] | None = None,
        preview: list[dict[str, Any]] | None = None,
    ) -> None:
        if selection is not None:
            self.selection = list(selection)
        if preview is not None:
            self.preview = list(preview)
        self.push()

    def focus_on(self, bounds: list[float]) -> None:
        """Move the view to ``[min_e, min_n, max_e, max_n]`` (LV95) with some surroundings."""
        if not self.is_deleted:
            _preview_js(f"samDxfpFocus('{self.page.dxfp_view_id}', {json.dumps(bounds)})", self.page.dxfp_card)

    def items(self) -> dict[str, list[dict[str, Any]]]:
        return {"selection": list(self.selection), "preview": list(self.preview)}

    def push(self) -> None:
        """Send the current items to the browser (stored there per viewport and redrawn after every SVG load)."""
        if self.is_deleted:
            return
        _preview_js(
            f"samDxfpOverlay('{self.page.dxfp_view_id}', {json.dumps(self.items(), separators=(',', ':'))})",
            self.page.dxfp_card,
        )


def runner_for(project_directory: Path) -> DxfJobRunner:
    """One job runner per project, shared across page visits so a running Popen stays tracked."""
    key = Path(project_directory).resolve()
    if key not in _RUNNERS:
        _RUNNERS[key] = DxfJobRunner(key)
    return _RUNNERS[key]


def page_blocked_text(project_directory: Path | str) -> str | None:
    """Text shown instead of the DXF page, or None when the page can be built.

    FlurSeg projects get the engine reason ("DXF/IFC nur mit SAM3"); otherwise the not-classified hint."""
    from samcloud.app.processing import project_uses_flurseg

    reason = dxf_unavailable_reason(project_directory)
    if reason is None:
        return None
    return (
        reason if project_uses_flurseg(project_directory) else t("dxf.page.not_ready")
    )


def redirect_to_plan(request: Request) -> RedirectResponse:
    """``/dxf`` (old address): the DXF view, with the same query parameters."""
    query = request.url.query
    return RedirectResponse(f"/dxf/{VIEW_PLAN}{f'?{query}' if query else ''}")


def render_plan() -> None:
    """The DXF view (``/dxf/plan``)."""
    render(VIEW_PLAN)


def render_ifc() -> None:
    """The IFC view (``/dxf/ifc``)."""
    render(VIEW_IFC)


def render(view: str = VIEW_PLAN) -> None:
    """Render the DXF or the IFC view of the active project."""

    def content() -> None:
        project_directory = state.active_project_directory
        if project_directory is None or state.active_project() is None:
            ui.label(t("dxf.page.no_project")).classes("sam-muted")
            return
        blocked = page_blocked_text(project_directory)
        if blocked is not None:
            ui.label(blocked).classes("sam-muted").mark("dxf-not-ready")
            return
        ui.add_head_html(_STYLE)
        ui.add_head_html(_PREVIEW_SCRIPT)
        runner = runner_for(project_directory)

        # Build the page (header, assistant panel, result canvas and IFC card) synchronously so the panel and the
        # viewer containers are visible at once.  Only the heavy IFC / pointcloud assets load in worker threads
        # (``build_ifc_card`` / ``build_dxf_preview_card`` / ``reload_model``); their "Loading 3D model..." bar and
        # the off-loop ``run.io_bound`` calls remain, so a slow asset load still never blocks the connection.
        try:
            controller = DxfPageController(project_directory, runner=runner)
            page = DxfPage(controller, view)
            page.sync_export_language()
            page.build()
        except Exception as error:  # noqa: BLE001 - a broken page shows the reason instead of a traceback
            LOGGER.exception("Could not prepare the DXF/IFC page")
            ui.label(t("ifc.viewer.load_failed", error=str(error)))

    render_page(t(f"dxf.page.title_{view}"), content, current_path=f"/dxf/{view}", wide=True)


def create_assistant_panel(page: "DxfPage", level_id: str) -> Any:
    """The AI assistant panel of a level, or None while the assistant is off, not configured or the level has no plan.

    Without a panel the page and both viewers stay exactly as before (no panel, no extra viewer props or handlers)."""
    from samcloud.app.components.assistant_panel import create_panel

    return create_panel(
        page.controller.project_dir,
        level_id,
        request_exports=page.request_assistant_exports,
        jobs_running=page.assistant_jobs_running,
        export_state=page.assistant_export_state,
        export_outcome=page.assistant_export_outcome,
        # the environment run of drone projects writes the DXF and the IFC together
        ifc_export=page.controller.mode == "indoor"
        or page.controller.uses_environment_chain,
        mode=page.controller.mode,
    )


def assistant_is_available(
    project_directory: Path, level_id: str, mode: str | None = None
) -> bool:
    """True when the assistant could work on the level (enabled, configured, its project type editable)."""
    from samcloud.app.components.assistant_panel import assistant_available

    return assistant_available(project_directory, level_id, mode)


def assistant_unavailable_reason(
    project_directory: Path, level_id: str, mode: str | None = None
) -> str | None:
    """i18n key of the hint line shown instead of the assistant (enabled, but the project / level is not supported)."""
    from samcloud.app.components.assistant_panel import (
        assistant_unavailable_reason as reason_for,
    )

    return reason_for(project_directory, level_id, mode)


def ai_choice_text(project_dir: Path | str | None = None) -> tuple[str, bool]:
    """("KI: Claude (Abo) · claude-sonnet-5-5", True) when the automatic AI review is on, else ("KI-Prüfung: aus", False).

    The project's ``settings.workflow.ai_review`` (provider / model / on-off for this project) wins over the global
    AI settings, exactly as in the jobs."""
    from samcloud.dxf import ai_review

    try:
        settings = ai_review.resolve_settings(project_dir=project_dir)
        if settings is None:
            return t("ai_review.page.choice_unavailable"), False
        active, _reason = ai_review.check_active(
            ai_review.run_override(None, project_dir), settings
        )
    except Exception:  # noqa: BLE001 - the page never breaks because of the AI settings
        return t("ai_review.page.choice_unavailable"), False
    if not active:
        return t("ai_review.page.choice_off"), False
    from samcloud.assistant.settings import model_label

    model = model_label(str(getattr(settings, "provider", "")), str(getattr(settings, "model", "") or ""))
    model = model or t("ai_review.page.model_recommended")
    return t(
        "ai_review.page.choice",
        provider=ai_review.provider_label(str(getattr(settings, "provider", ""))),
        model=model,
    ), True


def ai_setup_hint(project_dir: Path | str | None = None) -> str | None:
    """Setup hint of the chosen AI provider for this project ("Modell fehlt: `ollama pull ...`"); None when ready."""
    from samcloud.dxf import ai_review

    try:
        settings = ai_review.resolve_settings(project_dir=project_dir)
        if ai_review.run_override(None, project_dir) is False:
            return None
        return ai_review.setup_hint(settings)
    except Exception:  # noqa: BLE001
        return None


def ai_review_rows(controller: Any) -> list[tuple[str, dict[str, Any]]]:
    """``[(level label, newest review report)]`` from ``reports/ai_review_<scope>.json`` (levels in page order)."""
    from samcloud.dxf.ai_review import latest_reviews

    try:
        reviews = latest_reviews(controller.project_dir)
    except Exception:  # noqa: BLE001
        return []
    names: dict[str, str] = {}
    try:
        names = {
            str(level["id"]): str(level.get("name") or level["id"])
            for level in controller.available_levels()
        }
    except Exception:  # noqa: BLE001 - e.g. outdoor projects without levels
        names = {}
    order = list(names)

    def label(scope: str) -> str:
        if scope == "site":
            return t("ai_review.page.site")
        return t("ai_review.page.level", name=names.get(scope, scope))

    rows = [
        (label(scope), report)
        for scope, report in sorted(
            reviews.items(),
            key=lambda item: (
                order.index(item[0]) if item[0] in order else len(order),
                item[0],
            ),
        )
    ]
    return rows


def review_changes(report: dict[str, Any]) -> list[dict[str, str]]:
    """Changed elements of a review report (id, before, after, reason) for the expandable list."""
    from samcloud.dxf.ai_review import changed_elements

    try:
        return changed_elements(report)
    except Exception:  # noqa: BLE001 - an odd report never breaks the page
        return []


def review_suggestions(report: dict[str, Any]) -> list[str]:
    """What the AI suggests but could not carry out itself (not applied automatically)."""
    from samcloud.dxf.ai_review import suggestions

    try:
        return suggestions(report)
    except Exception:  # noqa: BLE001
        return []


def review_line(report: dict[str, Any]) -> str:
    """The summary line of a review report in the UI language (the stored ``line`` may be in another language)."""
    from samcloud.dxf.ai_review import format_summary_line

    return format_summary_line(report)


def review_notes(report: dict[str, Any]) -> list[tuple[str, bool]]:
    """One line per project note of the user: ``(text, not always sent)``.  The text says what the AI says it did about
    the note (when it answered) and when the note did not reach it."""
    answers = report.get("hint_answers") or {}
    missed = report.get("hints_missed") or {}
    turns = int(report.get("hint_turns") or 0)
    rows = []
    for number, note in enumerate(report.get("hints") or [], 1):
        count = int(missed.get(str(number)) or 0) if turns else 0
        if not turns or count >= turns:
            rows.append((t("ai_review.page.note_not_sent", note=note), True))
            continue
        answer = answers.get(str(number))
        text = t("ai_review.page.note_answer", note=note, answer=answer) if answer else t("ai_review.page.note", note=note)
        if count:
            text = f"{text} – {t('ai_review.page.note_partly_sent', count=count, turns=turns)}"
        rows.append((text, bool(count)))
    return rows


REVIEW_FAILING_SHOWN = 5


def review_score(report: dict[str, Any]) -> dict[str, Any]:
    """The quality score part of a review report for the card: ``{"line", "failing", "failing_count", "notes"}``.

    ``line`` is "Quality score: 72.4 → 81.0 of 100" (empty without a score), ``failing`` the top checks that still
    fail in the UI language with their score in percent, ``notes`` the lessons learned and the helper scripts used /
    adopted in this run."""
    from samcloud.app.i18n import current_language

    result: dict[str, Any] = {
        "line": "",
        "failing": [],
        "failing_count": 0,
        "notes": [],
    }
    try:
        before, after = report.get("score_before"), report.get("score_after")
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            result["line"] = t(
                "ai_review.page.score",
                before=f"{float(before):.1f}",
                after=f"{float(after):.1f}",
            )
        elif isinstance(before, (int, float)) or isinstance(after, (int, float)):
            result["line"] = t(
                "ai_review.page.score_only",
                score=f"{float(after if after is not None else before):.1f}",
            )
        if result["line"] and report.get("score_incomplete"):
            result["line"] += " " + t("ai_review.page.score_incomplete", count=len(report["score_incomplete"]))
        rows = (
            report.get("failing_after")
            if isinstance(after, (int, float))
            else report.get("failing_before")
        )
        rows = [row for row in (rows or []) if isinstance(row, dict)]
        title_key = (
            "title_de"
            if str(current_language() or "en").startswith("de")
            else "title_en"
        )
        result["failing_count"] = len(rows)
        for row in rows[:REVIEW_FAILING_SHOWN]:
            title = str(
                row.get(title_key) or row.get("title_en") or row.get("id") or ""
            )
            result["failing"].append(
                t(
                    "ai_review.page.failing_row",
                    title=title,
                    percent=int(round(100.0 * float(row.get("score") or 0.0))),
                )
            )
        learned = [item for item in (report.get("lessons_added") or [])]
        if learned:
            result["notes"].append(t("ai_review.page.learned", count=len(learned)))
        used = report.get("scripts_used") or {}
        if isinstance(used, dict) and used:
            result["notes"].append(
                t(
                    "ai_review.page.scripts",
                    names=", ".join(str(name) for name in list(used)[:6]),
                )
            )
        adopted = [str(name) for name in (report.get("scripts_adopted") or [])]
        if adopted:
            result["notes"].append(
                t("ai_review.page.scripts_adopted", names=", ".join(adopted[:6]))
            )
    except Exception:  # noqa: BLE001 - an odd report never breaks the page
        return {"line": "", "failing": [], "failing_count": 0, "notes": []}
    return result


def _banner(text: str, kind: str = "warning") -> ui.label:
    return ui.label(text).classes(f"sam-dxf-banner is-{kind} w-full")


def ifc_category_label(name: str, outdoor: bool) -> str:
    """Checkbox label of an IFC viewer category: outdoor names live in ``dxf.ifc_outdoor``, 'other' is shared."""
    if outdoor and name in bim_ui_data.SITE_CATEGORIES:
        return t(f"dxf.ifc_outdoor.{name}")
    return t(f"ifc.category.{name}")


class DxfPage:
    """Widget glue around DxfPageController; all decisions live in the controller."""

    def __init__(self, controller: DxfPageController, view: str = VIEW_PLAN) -> None:
        self.controller = controller
        self.view = view
        self.shared = page_state_for(controller.project_dir)
        self.shared.controller = controller
        self.shared.running = self.shared.running or export_queue.is_running(controller)
        self.seen_runs = self.shared.runs
        self.seen_aside = (self.controller.state.levels_meta or {}).get("set_aside")
        self.seen_kept = latest_folder(controller.project_dir)
        self.job_buttons: list[tuple[ui.button, bool]] = []
        targets = controller.review_targets()
        self.review_level: str | None = targets[0] if targets else None
        levels = controller.available_levels()
        self.compute_level: str | None = (
            str(levels[0]["id"])
            if controller.mode == "indoor" and len(levels) == 1
            else None
        )
        if controller.mode == "indoor" and self.shared.level in [str(level["id"]) for level in levels]:
            self.compute_level = self.review_level = self.shared.level
        self.ifc_choice: str | None = self.shared.ifc_choice
        self.update_row: ui.row | None = None
        self.update_error: ui.label | None = None
        self.outdated_row: ui.row | None = None
        self.outdated: list[str | None] = []
        self.side_canvas: DxfSideCanvas | None = None
        self.side_scale: float = controller.scale_factor
        self.side_rendered = False
        self.review_canvas: DxfReviewCanvas | None = None
        self.result_canvas: DxfReviewCanvas | None = None
        self.result_fullscreen = False
        self.result_row: ui.row | None = None
        self.result_opacity_slider: ui.slider | None = None
        self.run_all_button: ui.button | None = None
        self.env_rows: ui.column | None = None
        self.env_stage: ui.label | None = None
        self.env_progress: ui.linear_progress | None = None
        self.env_signature: str = ""
        self.env_ticks = 0
        self.hidden_layers: set[str] = set()
        self.measurement: dict[str, Any] | None = None
        self.job_stage: ui.label | None = None
        self.job_progress: ui.linear_progress | None = None
        self.cancel_button: ui.button | None = None
        self.job_log: ui.label | None = None
        self.measure_label: ui.label | None = None
        self.assistant: Any = (
            None  # AssistantPanel while the AI assistant is active for the shown level
        )
        self.assistant_hint = False  # assistant available, but the view shows another plan variant than ortho
        self.assistant_reason: str | None = (
            None  # assistant on, but the project type / level is not supported (i18n key)
        )
        self.dxfp_card: ui.card | None = None
        self.dxfp_view_id = f"samdxfp-{id(self)}"
        self.dxfp_url: str | None = (
            None  # versioned URL of the shown SVG preview (None: raster or nothing shown)
        )
        self.dxfp_version: int | None = None
        self.dxfp_view: DxfPreviewView | None = (
            None  # the preview as the assistant sees it (outdoor, assistant on)
        )
        self.refresh_after_turn = False  # an environment run ended during an assistant turn: rebuild the page afterwards

    # the export queue belongs to the project, not to one page: it goes on after a switch between the views

    @property
    def assistant_queue(self) -> list[tuple[str, str | None]]:
        return self.shared.queue

    @assistant_queue.setter
    def assistant_queue(self, value: list[tuple[str, str | None]]) -> None:
        self.shared.queue = value

    @property
    def assistant_job(self) -> str | None:
        return self.shared.job

    @assistant_job.setter
    def assistant_job(self, value: str | None) -> None:
        self.shared.job = value

    @property
    def assistant_outcome(self) -> dict[str, Any]:
        return self.shared.outcome

    @assistant_outcome.setter
    def assistant_outcome(self, value: dict[str, Any]) -> None:
        self.shared.outcome = value

    # ------------------------------------------------------------------ frame

    def build(self) -> None:
        with ui.column().classes("w-full gap-4"):
            limit_wait_notice(lambda: self.controller.project_dir)
            self.body()
        ui.timer(1.0, self.poll)

    def sync_export_language(self) -> None:
        """Re-export once per controller when the last export was written in another language (idempotent: the
        controller does nothing when the language matches or a job is running)."""
        if getattr(self.controller, "_page_language_synced", False):
            return
        self.controller._page_language_synced = True  # type: ignore[attr-defined]
        try:
            started = bool(self.controller.sync_export_language())
        except Exception as error:  # noqa: BLE001 - a failed language refresh never blocks the page
            LOGGER.warning(
                "DXF export language refresh failed (%s)", type(error).__name__
            )
            started = False
        if started:
            export_queue.job_started(self.shared, "export")

    @ui.refreshable_method
    def body(self) -> None:
        self.job_buttons = []
        self.side_canvas = None
        self.review_canvas = None
        self.run_all_button = None
        self.env_rows = self.env_stage = self.env_progress = None
        self.env_signature = ""
        self.job_stage = self.job_progress = self.cancel_button = self.job_log = None
        self.build_header()
        if self.controller.profile_required:
            self.build_profile_required()
            return
        blocked = self.controller.blocked_message
        if blocked is not None:
            _banner(blocked, "error").props("data-testid=blocked")
            return
        self.build_compute_card()
        self.build_results()
        if self.view == VIEW_PLAN and not self.controller.uses_environment_chain:
            # The ortho/clean-plan settings and review have no effect on the outdoor environment chain.
            with (
                ui.expansion(t("dxf.page.advanced"), icon="tune", value=False)
                .classes("w-full")
                .mark("advanced")
            ):
                self.stale_banner()
                self.build_preparation()
                if self.controller.mode == "indoor":
                    self.build_side_view()
                self.build_review_section()
        self.apply_busy(self.controller.is_running() or self.env_running())

    @ui.refreshable_method
    def build_results(self) -> None:
        self.result_canvas = None
        self.result_row = None
        self.result_opacity_slider = None
        self.result_fullscreen = False
        self.ifc_viewer = None
        self.ifc_row = None
        self.ifc_fullscreen = False
        self.dxfp_body = None
        self.dxfp_card = None
        self.dxfp_row = None
        self.dxfp_fullscreen = False
        self.assistant = self.assistant_for_view()
        self.dxfp_view = (
            DxfPreviewView(self)
            if self.assistant is not None and self.controller.uses_environment_chain
            else None
        )
        self.build_update_status()
        if self.view == VIEW_IFC:
            self.build_ifc_card()
        else:
            self.build_plan_view()
        self.build_export_card()
        self.build_ai_review_card()
        self.build_assistant_card()

    def build_plan_view(self) -> None:
        """The 2D plan; drone projects show the preview of the published DXF."""
        if self.controller.uses_environment_chain:
            if not self.controller.outdoor_export_files() or self.shown_plan() is not None:
                self.build_result_card()
            self.build_dxf_preview_card()
        else:
            self.build_result_card()

    def build_assistant_card(self) -> None:
        """The chat card below the view (or the variant / reason hint at the same place)."""
        if self.assistant is not None:
            if self.dxfp_view is not None:
                self.assistant.attach_preview(
                    self.dxfp_view
                )  # outdoor: picks / colours in the DXF preview (LV95)
            elif self.result_canvas is not None:
                self.assistant.attach_canvas(self.result_canvas)
            self.assistant.render()
        elif self.assistant_hint:
            self.build_assistant_variant_hint()
        elif self.assistant_reason:
            self.build_assistant_reason_hint()

    # ------------------------------------------------------------------ state of the shown view

    def build_update_status(self) -> None:
        """"Updating ..." while an export of this view runs or waits, and the reason when its last export failed."""
        with ui.row().classes("items-center gap-3 w-full sam-dxf-banner is-info").props("role=status").mark("view-updating") as row:
            ui.spinner(size="sm")
            ui.label(t(f"dxf.view_status.updating_{self.view}"))
        self.update_row = row
        self.update_error = _banner("", "error").props("role=alert").mark("view-update-failed")
        self.outdated = self.outdated_storeys()
        with ui.row().classes("items-center gap-3 w-full sam-dxf-banner is-info").props("role=status").mark("view-outdated") as row:
            ui.icon("update").classes("text-lg")
            ui.label(t(f"dxf.view_status.outdated_{self.view}")).classes("flex-1")
            self.job_button(t("dxf.view_status.update_now"), "refresh", self.update_outdated).mark("view-update-now")
        self.outdated_row = row
        self.refresh_update_status(self.assistant_jobs_running())

    def shown_storeys(self) -> list[str | None] | None:
        """Storeys the shown view draws ([None] = the outdoor site); None while it shows all of them."""
        controller = self.controller
        if controller.mode != "indoor":
            return [None]
        if self.view == VIEW_PLAN:
            level = self.shown_level()
            return None if level is None else [level]
        key = bim_ui_data.default_ifc_key(controller.project_dir, self.compute_level, self.ifc_choice)
        return None if key is None or key == bim_ui_data.BUILDING_KEY else [key]

    def view_is_updating(self, running: bool) -> bool:
        """True while a running or queued job will write new files for the shown storey of this view."""
        steps = list(self.shared.queue)
        if running:
            steps.append(export_queue.running_step(self.shared))
        shown = self.shown_storeys()
        return any(
            self.view in export_queue.views_of(action, self.controller)
            and (level is None or shown is None or level in shown)
            for action, level in steps
        )

    def view_error(self) -> str:
        """Why the last export of the shown storey failed ('' = it worked); the building view names the storey."""
        shown = self.shown_storeys()
        failed = {level: error for (view, level), error in self.shared.failed.items() if view == self.view}
        if shown is not None:
            return next((failed[level] for level in shown if level in failed), "")
        return " · ".join(
            error if level is None else f"{self.controller.level_display_label(level)}: {error}"
            for level, error in failed.items()
        )

    def refresh_update_status(self, running: bool) -> None:
        if self.update_row is None or self.update_error is None or self.update_row.is_deleted:
            return
        updating = self.view_is_updating(running)
        error = "" if updating else self.view_error()
        self.update_row.set_visibility(updating)
        self.update_error.set_text(error)
        self.update_error.set_visibility(bool(error))
        self.outdated_row.set_visibility(bool(self.outdated) and not updating and not error)

    def outdated_storeys(self) -> list[str | None]:
        """Shown storeys whose exported file is older than the plan or its edits, read from the files: the exports still
        waiting when the app was closed (nothing else remembers them)."""
        controller = self.controller
        levels = self.shown_storeys()
        if levels is None:
            levels = [str(level["id"]) for level in controller.available_levels()]
        return [level for level in levels if controller.export_outdated(level, self.view)]

    def update_outdated(self) -> None:
        """"Update now" in the banner: export DXF and IFC of the outdated storeys again."""
        levels, self.outdated = self.outdated, []
        self.request_exports([(action, level) for level in levels for action in self.assistant_update_actions(level)])

    def job_button(
        self, label: str, icon: str, on_click: Callable[[], Any], enabled: bool = True
    ) -> ui.button:
        button = (
            ui.button(label, icon=icon, on_click=on_click)
            .props("no-caps unelevated")
            .classes("sam-button-secondary")
        )
        self.job_buttons.append((button, enabled))
        return button

    def apply_busy(self, running: bool) -> None:
        self.job_buttons = [
            (button, enabled)
            for button, enabled in self.job_buttons
            if not button.is_deleted
        ]
        for button, enabled in self.job_buttons:
            button.set_enabled(enabled and not running)
        if self.cancel_button is not None:
            self.cancel_button.set_visibility(
                not self.controller.uses_environment_chain
                if running
                else export_queue.waits_for_splat(self.shared)
            )

    # ------------------------------------------------------------------ header

    def build_header(self) -> None:
        controller = self.controller
        with ui.card().classes("w-full"):
            with ui.row().classes("items-center w-full gap-6"):
                ui.label(controller.project_name).classes("sam-section-title")
                ui.label(
                    t("dxf.header.mode", mode=_mode_label(controller.mode))
                ).classes("sam-muted").props("data-testid=mode")
                ui.label(
                    t(
                        "dxf.header.profile",
                        profile=controller.profile or t("dxf.header.not_set"),
                    )
                ).classes("sam-muted")
                ui.label(t("dxf.header.scale", status=controller.scale_status)).classes(
                    "sam-muted"
                )
            ui.label(
                t("dxf.header.point_source", source=controller.source_label)
            ).classes("sam-muted text-sm").mark("point-source")
            with ui.row().classes("items-end w-full gap-3"):
                current = controller.las_path
                if not controller.uses_environment_chain:
                    # The classified PLY is used automatically; the field is only for choosing another LAS file
                    # (the environment chain always reads the project's own classified cloud, so it has no selector).
                    shown = (
                        ""
                        if current is None or controller.source_is_ply
                        else str(current)
                    )
                    las_input = (
                        ui.input(
                            t("dxf.header.las_file"),
                            value=shown,
                            placeholder=t("dxf.header.las_placeholder"),
                        )
                        .classes("flex-1")
                        .props("outlined dense")
                        .mark("las-path")
                    )
                    ui.button(
                        t("dxf.header.use_las"),
                        icon="check",
                        on_click=lambda: self.choose_las(las_input.value),
                    ).props("flat no-caps")
                    if controller.las_is_custom:
                        ui.button(
                            t("dxf.header.project_cloud"),
                            icon="restart_alt",
                            on_click=lambda: self.choose_las(None),
                        ).props("flat no-caps")
                mode_options = {
                    "auto": t("dxf.header.mode_auto"),
                    "indoor": t("dxf.header.mode_indoor"),
                    "outdoor": t("dxf.header.mode_outdoor"),
                }
                ui.select(
                    mode_options,
                    label=t("dxf.header.mode_label"),
                    value=controller.state.mode_override or "auto",
                    on_change=lambda event: self.set_mode(event.value),
                ).classes("w-40").props("outlined dense").mark("mode-select")
                if controller.state.profile_name and not controller.profile_required:
                    ui.select(
                        list(MODEL_PROFILES),
                        label=t("dxf.header.profile_label"),
                        value=controller.state.profile_name,
                        on_change=lambda event: self.set_profile(event.value),
                    ).classes("w-48").props("outlined dense").mark("profile-change")
            if current is None or not current.is_file():
                _banner(t("dxf.header.no_cloud"), "warning")

    def build_profile_required(self) -> None:
        with ui.card().classes("w-full"):
            _banner(t("dxf.header.profile_missing"), "info")
            ui.select(
                list(MODEL_PROFILES),
                label=t("dxf.header.profile_required"),
                value=None,
                on_change=lambda event: self.set_profile(event.value),
            ).classes("w-72").props("outlined dense").mark("profile-required")

    def choose_las(self, path: str | None) -> None:
        try:
            self.controller.set_las_path(path.strip() if path else None)
        except ValueError as error:
            ui.notify(str(error), type="negative")
            return
        self.body.refresh()

    def set_mode(self, value: str | None) -> None:
        self.controller.set_mode_override(None if value in (None, "auto") else value)
        targets = self.controller.review_targets()
        self.review_level = targets[0] if targets else None
        self.body.refresh()

    def set_profile(self, value: str | None) -> None:
        if not value:
            return
        self.controller.set_profile(value)
        self.body.refresh()

    # ------------------------------------------------------------------ jobs

    def build_job_bar(self) -> None:
        status = self.controller.job_status()
        with ui.row().classes("items-center w-full gap-3 no-wrap"):
            self.job_stage = ui.label("").classes("text-sm").mark("job-stage")
            self.job_progress = ui.linear_progress(value=0.0, show_value=False).classes(
                "flex-1"
            )
            self.build_cancel_button()
        self.job_log = ui.label("").classes("sam-dxf-log w-full")
        self.update_job_bar(status, self.controller.is_running())

    def build_cancel_button(self) -> None:
        self.cancel_button = ui.button(
            t("common.cancel"), icon="stop", on_click=self.cancel
        ).props("flat no-caps color=negative")

    def update_job_bar(self, status: dict[str, Any], running: bool) -> None:
        if self.job_stage is None or self.job_progress is None or self.job_log is None:
            return
        waiting = False
        raw_action = str(status.get("action", ""))
        action = _action_label(raw_action, raw_action or t("dxf.job.fallback"))
        job_state = str(status.get("state", "idle"))
        if running:
            self.job_stage.set_text(
                t(
                    "dxf.job.running",
                    action=action,
                    stage=_stage_label(str(status.get("stage", ""))),
                    percent=f"{float(status.get('fraction', 0.0)) * 100:.0f}",
                )
            )
        elif waiting := export_queue.waits_for_splat(self.shared):
            self.job_stage.set_text(self.waiting_text())
        elif job_state == "idle":
            self.job_stage.set_text(t("dxf.job.idle"))
        else:
            message = f" - {status['message']}" if status.get("message") else ""
            self.job_stage.set_text(
                t(
                    "dxf.job.last",
                    action=action,
                    state=job_state_label(job_state),
                    message=message,
                )
            )
        self.job_progress.set_value(
            float(status.get("fraction", 0.0))
            if running or (job_state == "done" and not waiting)
            else 0.0
        )
        show_log = not running and not waiting and job_state in ("failed", "cancelled", "unknown")
        self.job_log.set_text(
            "\n".join(self.controller.log_tail(25)) if show_log else ""
        )
        self.job_log.set_visibility(show_log)
        if self.cancel_button is not None:
            self.cancel_button.set_visibility(running or waiting)

    def start(
        self, action: str, level_id: str | None = None, *, force: bool = False, review_open: bool = False
    ) -> None:
        # a continued review does not queue behind a splat: the queue would start it as a full one
        if not review_open and self.queue_after_splat((action, level_id), force, self.follow_up_exports(action, level_id)):
            return
        try:
            with export_queue.one_run(self.shared, new=True):
                self.controller.start_job(action, level_id, force=force, **({"review_open": True} if review_open else {}))
        except (ValueError, RuntimeError) as error:
            ui.notify(str(error), type="negative")
            return
        follow_ups = self.follow_up_exports(action, level_id)
        if follow_ups:
            self.assistant_queue = follow_ups + [step for step in self.assistant_queue if step not in follow_ups]
            self.assistant_outcome = export_queue.no_outcome()
            self.shared.manual = action
        export_queue.job_started(self.shared, action, level_id)
        self.apply_busy(True)
        self.update_job_bar(self.controller.job_status(), True)
        self.refresh_update_status(True)
        ui.notify(t("dxf.job.started", action=_action_label(action)))

    def queue_after_splat(self, step: tuple[str, str | None], force: bool, follow_ups: list[tuple[str, str | None]]) -> bool:
        """Let a computation wait while a Gaussian splat uses the graphics card; False when it can start now."""
        if self.controller.blocked_message is not None or not export_queue.needs_gpu(step[0]) or splat_jobs.running_project() is None:
            return False
        steps = [step, *follow_ups]
        self.assistant_queue = steps + [other for other in self.assistant_queue if other not in steps]
        self.assistant_outcome = export_queue.no_outcome()
        self.shared.forced = step if force else None
        self.shared.limit_run = ""
        self.show_waiting()
        return True

    def waiting_text(self) -> str:
        return t("dxf.job.waits_for_splat", action=_action_label(self.assistant_queue[0][0]))

    def show_waiting(self) -> None:
        if self.controller.uses_environment_chain:
            self.update_environment_status()
        else:
            self.update_job_bar(self.controller.job_status(), False)
        self.refresh_update_status(False)
        ui.notify(self.waiting_text(), type="info")

    def follow_up_exports(self, action: str, level_id: str | None) -> list[tuple[str, str | None]]:
        """Exports that keep the DXF and the IFC on the same model after a manual step ("Compute everything" writes both
        itself; the IFC of projects without the environment chain exists indoors only)."""
        indoor = self.controller.mode == "indoor"
        if action == "clean_plan":
            return [("export", level_id)] + ([("export_ifc", level_id)] if indoor else [])
        if action == "export" and indoor:
            levels = [level_id] if level_id is not None else self.controller.review_targets()
            return [("export_ifc", level) for level in levels if self.controller.assistant_export_ready(level)]
        return []

    async def cancel(self) -> None:
        if self.cancel_button is not None:
            self.cancel_button.disable()
        if self.controller.uses_environment_chain:  # its button only takes a waiting run back
            if not self.env_running() and export_queue.waits_for_splat(self.shared):
                self.assistant_queue, self.shared.forced = [], None
                self.refresh_update_status(False)
            self.cancel_button.enable()
            self.update_environment_status()
            return
        if export_queue.waits_for_splat(self.shared) and not self.controller.is_running():
            self.assistant_queue, self.shared.forced = [], None
            self.cancel_button.enable()
        else:
            await run.io_bound(self.controller.cancel_job)
        self.poll()

    def poll(self) -> None:
        if self.controller.uses_environment_chain:
            self.poll_environment()
            return
        export_queue.advance(self.shared)
        if self.seen_runs != self.shared.runs:
            self.show_finished_run()
            return
        running = self.controller.is_running()
        status = self.controller.job_status()
        self.update_job_bar(status, running)
        self.refresh_update_status(running)
        self.apply_busy(running)
        if self.assistant is not None:
            self.assistant.update_jobs(running, status)

    def notify_finished_run(self) -> None:
        last = self.shared.last
        job_state, warning = str(last.get("state") or ""), str(last.get("warning") or "")
        text = t(
            "dxf.job.finished",
            action=_action_label(str(last.get("action", "")), t("dxf.job.fallback")),
            state=job_state_label(job_state or "finished"),
        )
        ui.notify(
            f"{text} – {warning}" if warning else text,
            type="warning" if warning or job_state == "cancelled" else "positive" if job_state == "done" else "negative",
        )
        self.notify_failed_export()

    def notify_storeys_set_aside(self, aside: dict[str, str]) -> None:
        """A new detection replaced storeys with assistant files (:mod:`samcloud.assistant.storeys`)."""
        from samcloud.app.components.assistant_panel import forget_level

        for level_id in aside:
            forget_level(self.controller.project_dir, level_id)
        self.assistant = None  # the kept panel still holds them
        ui.notify(t("assistant.panel.storeys_set_aside", names=", ".join(aside.values())), type="warning", timeout=0, close_button=True)

    def notify_failed_export(self) -> None:
        last = self.shared.last
        if last.get("ours") and last.get("state") != "done":
            ui.notify(t("assistant.panel.export_failed", action=_action_label(str(last["action"]))), type="warning")

    def show_finished_run(self) -> None:
        """A run of the project ended since this page last looked (whoever started it): show the new files."""
        self.seen_runs = self.shared.runs
        known, self.seen_aside = self.seen_aside, (self.controller.refresh_state().levels_meta or {}).get("set_aside")
        self.notify_finished_run()
        if self.seen_aside and self.seen_aside != known:
            self.notify_storeys_set_aside(self.seen_aside)
        kept, self.seen_kept = self.seen_kept, latest_folder(self.controller.project_dir)
        if self.seen_kept and self.seen_kept != kept:
            ui.notify(t("dxf.compute.storeys_kept", folder=self.seen_kept), type="info", timeout=0, close_button=True)
        if self.shared.job is not None:
            # the next assistant export step runs: rebuild the viewers once after the last step
            self.reload_viewers()
            self.show_started_export()
            return
        levels = self.controller.available_levels()
        if self.controller.mode == "indoor" and self.compute_level is None and len(levels) == 1:
            self.compute_level = str(levels[0]["id"])
        targets = self.controller.review_targets()
        if self.review_level not in targets:
            self.review_level = targets[0] if targets else None
        self.body.refresh()

    def show_started_export(self) -> None:
        """An export of the queue has just started."""
        self.apply_busy(True)
        if self.controller.uses_environment_chain:
            self.update_environment_status()
        else:
            self.update_job_bar(self.controller.job_status(), True)
        self.refresh_update_status(True)
        if self.assistant is not None:
            self.assistant.update_jobs(True, None if self.controller.uses_environment_chain else self.controller.job_status())
        ui.notify(t("dxf.job.started", action=_action_label(self.shared.job or "")))

    # ------------------------------------------------------------------ AI assistant

    def assistant_for_view(self) -> Any:
        """The assistant panel for the level of the result view (kept across refreshes), or None.

        The assistant edits the ortho plan_model only: in another plan variant the page shows a hint line with a
        switch button instead (``self.assistant_hint``), and only when the assistant would otherwise be available.
        When the assistant is on but the project type / level cannot be edited (drone projects until their domain is
        ready, outdoor without environment chain, no plan yet) one hint line names the reason (``self.assistant_reason``)."""
        controller = self.controller
        self.assistant_hint = False
        self.assistant_reason = None
        storey = self.assistant_storey()
        if controller.mode == "indoor" and storey is None:
            return None
        level_id = level_key(storey if controller.mode == "indoor" else None)
        # drone projects: the domain registry picks the outdoor domain (Scene of the environment chain); the ortho plan
        # variant does not matter there
        if (
            not controller.uses_environment_chain
            and controller.state.plan_variant != "ortho"
        ):
            self.assistant_hint = assistant_is_available(
                controller.project_dir, level_id, controller.mode
            )
            return None
        current = self.assistant
        if (
            current is not None
            and current.level_id == level_id
            and current.service.is_available()[0]
        ):
            return current
        panel = create_assistant_panel(self, level_id)
        if panel is None:
            self.assistant_reason = assistant_unavailable_reason(
                controller.project_dir, level_id, controller.mode
            )
        return panel

    def build_assistant_variant_hint(self) -> None:
        """One line instead of the assistant panel while the view shows another plan variant than the ortho plan."""
        with (
            ui.row()
            .classes("items-center gap-3 w-full no-wrap sam-dxf-banner is-info")
            .mark("assistant-variant-hint")
        ):
            ui.icon("smart_toy").classes("text-lg")
            ui.label(t("assistant.panel.variant_hint")).classes("flex-1")
            ui.button(
                t("assistant.panel.variant_switch"),
                icon="swap_horiz",
                on_click=self.switch_to_ortho_view,
            ).props("flat dense no-caps").mark("assistant-variant-switch")

    def build_assistant_reason_hint(self) -> None:
        """One line instead of the assistant panel while the assistant cannot work on this project / level."""
        with (
            ui.row()
            .classes("items-center gap-3 w-full no-wrap sam-dxf-banner is-info")
            .mark("assistant-unsupported-hint")
        ):
            ui.icon("smart_toy").classes("text-lg")
            ui.label(t(self.assistant_reason or "assistant.agent.no_plan")).classes(
                "flex-1"
            )

    def switch_to_ortho_view(self) -> None:
        self.controller.set_plan_variant("ortho")
        self.body.refresh()

    def assistant_busy(self) -> bool:
        """True while the assistant panel waits for a model answer."""
        return bool(
            self.assistant is not None and getattr(self.assistant, "busy", False)
        )

    def assistant_jobs_running(self) -> bool:
        """The job that blocks accept / undo: the environment job on drone projects, else the DXF job."""
        if self.controller.uses_environment_chain:
            return self.controller.environment_running()
        return self.controller.is_running()

    def assistant_export_state(self) -> tuple[str | None, list[str]]:
        return self.assistant_job, [action for action, _level in self.assistant_queue]

    def assistant_export_outcome(self) -> dict[str, Any]:
        return dict(self.assistant_outcome)

    def assistant_level(self) -> str | None:
        """Level the assistant works on (None = the outdoor site)."""
        return self.assistant_storey() if self.controller.mode == "indoor" else None

    def assistant_storey(self) -> str | None:
        """Indoor storey of the assistant: the selected storey; while the IFC card shows the building view (all storeys)
        and no storey is selected, use the displayed plan or the first storey. None otherwise."""
        if self.compute_level is not None or self.controller.mode != "indoor":
            return self.compute_level
        try:
            if (
                bim_ui_data.default_ifc_key(
                    self.controller.project_dir, None, getattr(self, "ifc_choice", None)
                )
                != bim_ui_data.BUILDING_KEY
            ):
                return None
            level = self.controller.default_result_level()
            if level is not None:
                return level
            levels = self.controller.available_levels()
        except Exception:  # noqa: BLE001 - no storey list: no assistant
            return None
        return str(levels[0]["id"]) if levels else None

    def assistant_update_actions(self, level: str | None) -> list[str]:
        """Jobs that bring DXF and IFC up to date after accept / undo.

        The export steps run on the existing (possibly stale) clean plan; when the export cannot run on it at all
        (no cached clean plan, no point source) the full computation of the level runs instead, whose hooks re-apply
        the accepted edits before its own DXF and IFC export.  Drone projects run the domain's fast environment job."""
        if self.controller.uses_environment_chain:
            actions: list[str] = []
            if self.assistant is not None:
                try:
                    actions = [
                        str(action)
                        for action in self.assistant.service.export_actions()
                    ]
                except Exception as error:  # noqa: BLE001 - fall back to the known outdoor action
                    LOGGER.info(
                        "assistant: export jobs unknown (%s)", type(error).__name__
                    )
            return [
                action for action in actions if parse_env_action(action) is not None
            ] or [ENV_ASSISTANT_ACTION]
        if not self.controller.assistant_export_ready(level):
            return ["run_all"]
        if (
            self.assistant is not None
        ):  # the domain of the edited level knows its export jobs
            try:
                actions = list(self.assistant.service.export_actions())
            except Exception as error:  # noqa: BLE001 - fall back to the mode rule below
                LOGGER.info("assistant: export jobs unknown (%s)", type(error).__name__)
                actions = []
            if actions:
                return actions
        return (
            ["export", "export_ifc"] if self.controller.mode == "indoor" else ["export"]
        )

    def request_assistant_exports(self) -> bool:
        """After accept / undo (or "Export again"): show the edited plan at once, then update DXF and IFC by themselves."""
        level = self.assistant_level()
        self.reload_viewers()  # the 2D plan shows the accepted / undone edit before any job ran
        return self.request_exports([(action, level) for action in self.assistant_update_actions(level)])

    def request_exports(self, steps: list[tuple[str, str | None]]) -> bool:
        """Replace the waiting exports by ``steps`` and start; a running job is waited for."""
        self.assistant_outcome = export_queue.no_outcome()
        self.shared.manual = self.shared.forced = None
        self.assistant_queue = steps
        self.shared.limit_run = ""  # a new run for the usage limit; a running job has got its own at its start
        if self.assistant_jobs_running():
            return True  # started when the running job ends
        if export_queue.waits_for_splat(self.shared):
            self.show_waiting()
            return True
        if not export_queue.start_next(self.shared):
            self.refresh_update_status(False)
            ui.notify(str(self.assistant_outcome["error"]), type="negative")
            return False
        self.show_started_export()
        return True

    def reload_viewers(self) -> None:
        """Point the shown view (2D result canvas or IFC viewer) at the current files (versioned URLs) without rebuilding it;
        the browser loads only what changed (a payload / model URL with a new version token).  Drone projects also
        reload the SVG preview of the published DXF (rebuilt when the DXF is newer, versioned ``?v=`` URL)."""
        self.reload_dxf_preview()
        level = self.assistant_level()
        canvas = self.result_canvas
        if (
            canvas is not None
            and not canvas.is_deleted
            and self.controller.state.plan_variant == "ortho"
        ):
            canvas.set_payload(payload_url(self.controller, level, "ortho"))
        viewer = getattr(self, "ifc_viewer", None)
        if viewer is None or viewer.is_deleted:
            return
        key = (
            bim_ui_data.BUILDING_KEY
            if getattr(self, "ifc_key", None) == bim_ui_data.BUILDING_KEY
            else level_key(level)
        )
        glb = bim_ui_data.glb_path(self.controller.project_dir, key)
        if glb is None:
            return
        try:
            url = model_url(key, glb.stat().st_mtime_ns)
        except OSError:
            return
        if viewer.props.get("src") == url:
            return
        self.ifc_pending_url = url

        async def reload_model() -> None:
            assets = await run.io_bound(
                load_ifc_assets, self.controller.project_dir, key, key, None
            )
            if (
                assets is None
                or viewer.is_deleted
                or viewer is not self.ifc_viewer
                or self.ifc_pending_url != url
            ):
                return
            if assets.key == key and assets.config:
                self.ifc_data = assets.data
                viewer.show(
                    assets.url,
                    assets.config["by_node"],
                    assets.config["storey_by_node"],
                )

        ui.timer(0, reload_model, once=True)

    # ------------------------------------------------------------------ simple workflow

    def primary_job_button(
        self, label: str, icon: str, on_click: Callable[[], Any], enabled: bool = True
    ) -> ui.button:
        button = self.job_button(label, icon, on_click, enabled=enabled)
        button.props("color=primary").classes("text-lg")
        return button

    def build_compute_card(self) -> None:
        controller = self.controller
        with ui.card().classes("w-full gap-3"):
            ui.label(t("dxf.compute.title")).classes("sam-section-title")
            self.build_ai_choice_line()
            force = ui.checkbox(t("dxf.compute.force"), value=False).classes("text-sm")
            if controller.uses_environment_chain:
                self.run_all_button = self.primary_job_button(
                    t("dxf.compute.run_all"),
                    "play_arrow",
                    lambda: self.start_environment(bool(force.value)),
                )
                self.run_all_button.mark("run-all")
                self.build_environment_settings()
                self.build_environment_status()
            elif controller.mode == "outdoor":
                self.run_all_button = self.primary_job_button(
                    t("dxf.compute.run_all"),
                    "play_arrow",
                    lambda: self.start("run_all", force=bool(force.value)),
                )
                self.run_all_button.mark("run-all")
                self.build_step_checklist(None)
            else:
                levels = controller.available_levels()
                if not levels:
                    self.primary_job_button(
                        t("dxf.compute.detect_storeys"),
                        "layers",
                        lambda: self.start("prepare_levels", force=bool(force.value)),
                    ).mark("prepare-levels")
                    self.build_step_checklist(None)
                else:
                    options = {
                        str(
                            level["id"]
                        ): f"{level['name']} ({float(level['floor_z']):.2f} m)"
                        for level in levels
                    }
                    ui.toggle(
                        options,
                        value=self.compute_level
                        if self.compute_level in options
                        else None,
                        on_change=lambda event: self.select_compute_level(event.value),
                    ).mark("storey-picker")
                    label = (
                        t("dxf.compute.run_all")
                        if self.compute_level is None
                        else t(
                            "dxf.compute.run_all_for", level=options[self.compute_level]
                        )
                    )
                    self.run_all_button = self.primary_job_button(
                        label,
                        "play_arrow",
                        lambda: self.start(
                            "run_all", self.compute_level, force=bool(force.value)
                        ),
                        enabled=self.compute_level is not None,
                    )
                    self.run_all_button.mark("run-all")
                    self.job_button(
                        t("dxf.compute.detect_again"),
                        "refresh",
                        lambda: self.start("prepare_levels", force=bool(force.value)),
                    ).props("flat")
                    self.build_step_checklist(self.compute_level)
            if not controller.uses_environment_chain:
                self.build_job_bar()

    def build_ai_choice_line(self) -> None:
        """Read-only "KI: <provider> · <model>" line with the model picker and the global settings link."""
        project_dir = self.controller.project_dir
        text, active = ai_choice_text(project_dir)
        text_label = None

        def open_picker() -> None:
            try:
                from samcloud.app.components.model_picker import open_model_picker

                def on_saved() -> None:
                    new_text, new_active = ai_choice_text(project_dir)
                    if text_label is not None and not getattr(
                        text_label, "is_deleted", False
                    ):
                        text_label.set_text(new_text)
                        if new_active:
                            text_label.classes(remove="sam-muted")
                        else:
                            text_label.classes(add="sam-muted")
                    ui.timer(0.05, fill_hint, once=True)
                    try:
                        assistant = getattr(self, "assistant", None)
                        if assistant is not None:
                            assistant.render.refresh()  # show the new model in the chat header
                    except Exception:  # noqa: BLE001 - the header refresh is best effort
                        pass

                open_model_picker(project_dir, on_saved=on_saved)
            except Exception as error:  # noqa: BLE001 - the line must never break
                LOGGER.warning("DXF AI model picker failed (%s)", type(error).__name__)
                ui.notify(t("assistant.panel.model_picker_failed"), type="negative")

        with ui.column().classes("gap-1"):
            with ui.row().classes("items-center gap-2 text-sm").mark("ai-choice"):
                ui.icon("auto_awesome" if active else "block").classes("sam-muted")
                text_label = (
                    ui.label(text)
                    .classes("sam-muted" if not active else "")
                    .mark("ai-choice-text")
                )
                ui.link(t("ai_review.page.change"), "/settings").classes(
                    "text-sm"
                ).mark("ai-choice-link")
                ui.button(
                    t("ai_review.page.choose_model"), icon="tune", on_click=open_picker
                ).props("flat dense no-caps").mark("ai-choice-model-button")
            hint_label = (
                ui.label("").classes("text-sm text-warning").mark("ai-setup-hint")
            )
            hint_label.set_visibility(False)

        async def fill_hint() -> (
            None
        ):  # the check may ask the local Ollama server / the claude program: off the UI thread
            hint = await run.io_bound(ai_setup_hint, project_dir)
            if hint and not hint_label.is_deleted:
                hint_label.set_text(hint)
                hint_label.set_visibility(True)

        ui.timer(0.2, fill_hint, once=True)

    def continue_review(self, scope: str) -> None:
        """Check only what the last AI review of a level / the site left open; its changes stay."""
        if scope == "site":
            self.start_environment(False, review_open=True)
        else:
            self.start("run_all", scope, review_open=True)

    def build_ai_review_card(self) -> None:
        """Last automatic AI review per level / site (provider, model, edits, tokens, cost, time) + the undo hint."""
        from samcloud.dxf import ai_review

        reviews = ai_review_rows(self.controller)
        if not reviews and not ai_choice_text(self.controller.project_dir)[1]:
            return
        with ui.card().classes("w-full gap-2").mark("ai-review-card"):
            ui.label(t("ai_review.page.title")).classes("sam-section-title")
            if not reviews:
                ui.label(t("ai_review.page.none")).classes("sam-muted text-sm").mark(
                    "ai-review-none"
                )
                return
            for label, review in reviews:
                with ui.column().classes("gap-0 w-full").mark("ai-review-row"):
                    ui.label(label).classes("text-sm font-medium")
                    ui.label(review_line(review)).classes("text-sm").mark(
                        "ai-review-line"
                    )
                    if ai_review.can_continue(review):
                        left = len(review.get("open_elements") or [])
                        button = ui.button(
                            t("ai_review.page.continue_open", count=left) if left else t("ai_review.page.continue"),
                            icon="play_arrow",
                            on_click=lambda scope=str(review.get("scope") or ""): self.continue_review(scope),
                        ).props("outline no-caps").classes("self-start").mark("ai-review-continue")
                        button.set_enabled(not self.controller.is_running() and not self.controller.environment_running())
                        self.job_buttons.append((button, True))
                    summary = str(review.get("summary") or "").strip()
                    if summary:
                        ui.label(t("ai_review.page.summary", summary=summary)).classes(
                            "text-sm sam-muted"
                        ).mark("ai-review-summary")
                    notes = review_notes(review)
                    if notes:
                        ui.label(t("ai_review.page.notes")).classes("text-sm font-medium")
                        if any(missing for _text, missing in notes):
                            key = "notes_cut" if review.get("hint_turns") else "notes_unsent"
                            ui.label(t(f"ai_review.page.{key}")).classes("text-sm text-warning").mark("ai-review-notes-warning")
                        for text, missing in notes:
                            ui.label(text).classes("text-sm text-warning" if missing else "text-sm").mark("ai-review-note")
                    score = review_score(review)
                    if score[
                        "line"
                    ]:  # the quality score before -> after and what still fails
                        ui.label(score["line"]).classes("text-sm font-medium").mark(
                            "ai-review-score"
                        )
                    for extra in score["notes"]:
                        ui.label(extra).classes("text-sm sam-muted").mark(
                            "ai-review-score-note"
                        )
                    if score["failing"]:
                        with (
                            ui.expansion(
                                t(
                                    "ai_review.page.failing",
                                    count=score["failing_count"],
                                ),
                                icon="rule",
                                value=False,
                            )
                            .classes("w-full text-sm")
                            .mark("ai-review-failing")
                        ):
                            for text in score["failing"]:
                                ui.label(f"• {text}").classes("text-sm").mark(
                                    "ai-review-failing-row"
                                )
                    proposals = review_suggestions(review)
                    if proposals:
                        with (
                            ui.expansion(
                                t("ai_review.page.suggestions", count=len(proposals)),
                                icon="lightbulb",
                                value=False,
                            )
                            .classes("w-full text-sm")
                            .mark("ai-review-suggestions")
                        ):
                            for text in proposals:
                                ui.label(f"• {text}").classes("text-sm").mark(
                                    "ai-review-suggestion"
                                )
                    changes = review_changes(review)
                    if changes:
                        with (
                            ui.expansion(
                                t("ai_review.page.changes", count=len(changes)),
                                icon="list",
                                value=False,
                            )
                            .classes("w-full text-sm")
                            .mark("ai-review-changes")
                        ):
                            for change in changes:
                                with (
                                    ui.column()
                                    .classes("gap-0")
                                    .mark("ai-review-change")
                                ):
                                    ui.label(
                                        t(
                                            "ai_review.page.change_row",
                                            id=change["id"],
                                            before=change["before"] or "–",
                                            after=change["after"] or "–",
                                        )
                                    ).classes("text-sm")
                                    if change["reason"]:
                                        ui.label(
                                            t(
                                                "ai_review.page.change_reason",
                                                reason=change["reason"],
                                            )
                                        ).classes("text-xs sam-muted")
            ui.label(t("ai_review.page.undo_hint")).classes("text-sm sam-muted").mark(
                "ai-review-undo-hint"
            )

    def select_compute_level(self, level_id: str | None) -> None:
        self.compute_level = self.shared.level = level_id
        self.review_level = level_id
        self.hidden_layers = set()
        self.build_results.refresh()
        self.build_step_checklist.refresh(level_id)
        self.review_section.refresh()
        if self.run_all_button is None:
            return
        level = next(
            (
                item
                for item in self.controller.available_levels()
                if item["id"] == level_id
            ),
            None,
        )
        label = (
            t("dxf.compute.run_all")
            if level is None
            else t(
                "dxf.compute.run_all_for",
                level=f"{level['name']} ({float(level['floor_z']):.2f} m)",
            )
        )
        enabled = level is not None
        self.run_all_button.set_text(label)
        self.run_all_button.set_enabled(enabled and not self.controller.is_running())
        self.job_buttons = [
            (button, enabled if button is self.run_all_button else button_enabled)
            for button, button_enabled in self.job_buttons
        ]

    @ui.refreshable_method
    def build_step_checklist(self, level_id: str | None) -> None:
        controller = self.controller
        if controller.mode == "indoor" and level_id is None:
            ui.label(t("dxf.compute.select_storey")).classes("sam-muted text-sm")
            return
        box = ui.column().classes("gap-1")

        async def show_steps() -> None:
            card = await run.io_bound(controller.compute_card_rows, level_id)
            if card is None or box.is_deleted:
                return
            with box:
                for key, current in card["rows"]:
                    ui.label(
                        t(
                            "dxf.compute.step_row",
                            name=t(f"dxf.compute.step_{key}"),
                            status=_cache_status_label(current),
                        )
                    ).classes("sam-muted text-sm")

        ui.timer(0, show_steps, once=True)

    # ------------------------------------------------------------------ outdoor environment chain

    def env_running(self) -> bool:
        return (
            self.controller.uses_environment_chain
            and self.controller.environment_running()
        )

    def build_environment_settings(self) -> None:
        """Plan options of this drone project (``products/environment/settings.json`` over config/drone_outdoor.yaml)."""
        from samcloud.drone.project_settings import outdoor_labels_enabled

        switch = ui.switch(
            t("dxf.compute.env_labels"),
            value=outdoor_labels_enabled(self.controller.project_dir),
            on_change=lambda event: self.set_environment_labels(bool(event.value)),
        )
        switch.classes("text-sm").mark("env-labels")
        switch.tooltip(t("dxf.compute.env_labels_hint"))

    def set_environment_labels(self, enabled: bool) -> None:
        """Store the label switch; with a computed scene the plan is rewritten at once (fast CAD-only run, no AI review)."""
        from samcloud.drone.project_settings import set_override

        project_dir = self.controller.project_dir
        try:
            changed = set_override(project_dir, "dxf.labels.enabled", enabled)
        except (OSError, ValueError) as error:
            ui.notify(str(error), type="negative")
            return
        if not changed:
            return
        scene_ready = (
            Path(project_dir) / "products" / "environment" / "cache" / "scene.pkl"
        ).is_file()
        if (
            not scene_ready
            or self.env_running()
            or self.controller.blocked_message is not None
            or splat_jobs.command_line_run(project_dir)
        ):
            ui.notify(t("dxf.compute.env_labels_later"))
            return
        try:
            env_job.start_environment_job(
                project_dir, False, steps="scene", cad_only=True
            )
        except (ValueError, RuntimeError, OSError):
            ui.notify(t("dxf.compute.env_labels_later"))
            return
        export_queue.job_started(self.shared, export_queue.ENV_ACTION_PREFIX)
        self.apply_busy(True)
        self.update_environment_status()
        ui.notify(t("dxf.compute.env_labels_applying"))

    def build_environment_status(self) -> None:
        """Step lines + QA summary of the environment chain, refreshed by ``poll_environment``."""
        with ui.row().classes("items-center w-full gap-3 no-wrap"):
            self.env_stage = ui.label("").classes("text-sm").mark("env-stage")
            self.build_cancel_button()
        self.env_progress = ui.linear_progress(value=0.0, show_value=False).classes(
            "w-full"
        )
        self.env_rows = ui.column().classes("gap-1").mark("env-steps")
        self.env_signature = ""
        self.update_environment_status()

    def update_environment_status(self) -> None:
        if self.env_rows is None or self.env_stage is None or self.env_progress is None:
            return
        card = self.controller.compute_card_rows(None)
        status = card["status"]
        waiting = not status["running"] and export_queue.waits_for_splat(self.shared)
        signature = repr((card["rows"], card["qa"], status["state"], waiting, status.get("activity")))
        if signature == self.env_signature:
            return
        self.env_signature = signature
        if self.cancel_button is not None:
            self.cancel_button.set_visibility(waiting)
        steps = status["steps"]
        if status["running"]:
            done = sum(
                1 for item in steps if item["status"] in ("done", "failed", "skipped")
            )
            text = t("dxf.compute.env_progress", done=done, total=len(steps))
            if status.get("activity"):
                text += f" · {_stage_label(status['activity'])}"
            self.env_stage.set_text(text)
        elif waiting:
            self.env_stage.set_text(self.waiting_text())
        elif status["state"] == "finished":
            self.env_stage.set_text(t("dxf.compute.env_finished"))
        elif status["state"] == "failed":
            self.env_stage.set_text(
                t(
                    "dxf.compute.env_failed",
                    detail=f": {status['error']}" if status.get("error") else "",
                )
            )
        else:
            self.env_stage.set_text(t("dxf.compute.env_idle"))
        self.env_progress.set_value(
            float(status["progress"])
            if status["running"] or (status["state"] == "finished" and not waiting)
            else 0.0
        )
        self.env_rows.clear()
        with self.env_rows:
            for name, current, detail in card["rows"]:
                ui.label(
                    t(
                        "dxf.compute.env_step_row",
                        name=t(f"dxf.compute.env_steps.{name}"),
                        status=t(f"dxf.compute.env_status.{current}"),
                        detail=detail,
                    )
                ).classes("sam-muted text-sm")
            qa = card["qa"]
            if qa is None:
                ui.label(t("dxf.compute.env_qa_missing")).classes(
                    "sam-muted text-sm"
                ).mark("env-qa")
            else:
                ui.label(
                    t("dxf.compute.env_qa", passed=qa["passed"], total=qa["total"])
                ).classes("sam-muted text-sm").mark("env-qa")
                if qa["failed"]:
                    ui.label(
                        t("dxf.compute.env_qa_failed", rules=", ".join(qa["failed"]))
                    ).classes("sam-muted text-sm")

    def start_environment(self, rerun_all: bool, *, review_open: bool = False) -> None:
        if not review_open and self.queue_after_splat((export_queue.ENV_ACTION_PREFIX, None), rerun_all, []):
            return
        try:
            with export_queue.one_run(self.shared, new=True):
                self.controller.start_environment_job(rerun_all, **({"review_open": True} if review_open else {}))
        except (ValueError, RuntimeError) as error:
            ui.notify(str(error), type="negative")
            return
        export_queue.job_started(self.shared, export_queue.ENV_ACTION_PREFIX)
        self.apply_busy(True)
        self.update_environment_status()
        self.refresh_update_status(True)
        ui.notify(t("dxf.compute.env_started"))

    def poll_environment(self) -> None:
        """Every 2 s: re-read job_status/state.json; on completion refresh the downloads and IFC viewer."""
        self.env_ticks += 1
        if self.env_ticks % 2:
            return
        if self.refresh_after_turn and not self.assistant_busy():
            self.refresh_after_turn = False
            self.body.refresh()
            return
        export_queue.advance(self.shared)
        if self.seen_runs != self.shared.runs:
            self.show_finished_environment_run()
            return
        running = self.controller.environment_running()
        self.update_environment_status()
        self.refresh_update_status(running)
        self.apply_busy(running)
        if self.assistant is not None:
            self.assistant.update_jobs(
                running, self.assistant_env_progress() if running else None
            )

    def show_finished_environment_run(self) -> None:
        self.seen_runs = self.shared.runs
        done = self.shared.last.get("state") == "done"
        ui.notify(
            t("dxf.compute.env_finished") if done else t("dxf.compute.env_failed", detail=""),
            type="positive" if done else "negative",
        )
        self.notify_failed_export()
        if self.shared.job is not None:
            self.reload_viewers()
            self.show_started_export()
        elif self.shared.last.get("ours"):  # assistant update: viewers reloaded in place, no page rebuild
            if done:
                self.outdated = []
                self.reload_viewers()
            self.update_environment_status()
            self.refresh_update_status(False)
            self.apply_busy(False)
            if self.assistant is not None:
                self.assistant.update_jobs(False, None)
                self.assistant.refresh_all()
        elif self.assistant_busy():
            self.refresh_after_turn = True  # no page rebuild while the assistant answers; done after the turn
        else:
            self.body.refresh()

    def assistant_env_progress(self) -> dict[str, Any]:
        """Job status for the chat card's progress line while the environment run of an assistant update runs."""
        try:
            return {
                "fraction": float(
                    self.controller.environment_status().get("progress") or 0.0
                )
            }
        except Exception:  # noqa: BLE001 - the progress line is informative only
            return {"fraction": 0.0}

    # ------------------------------------------------------------------ stale + preparation

    @ui.refreshable_method
    def stale_banner(self) -> None:
        text = self.controller.stale_banner_text()
        if text:
            _banner(text).mark("stale-banner")

    def settings_changed(self) -> None:
        """Refresh only the staleness indicators; never regenerates anything."""
        self.stale_banner.refresh()
        self.review_status.refresh()

    def build_preparation(self) -> None:
        controller = self.controller
        indoor = controller.mode == "indoor"
        with ui.card().classes("w-full"):
            ui.label(t("dxf.prep.title")).classes("sam-section-title")
            with ui.row().classes("items-center gap-3"):
                self.job_button(
                    t("dxf.action.preview"), "grain", lambda: self.start("preview")
                )
                if indoor:
                    self.job_button(
                        t("dxf.action.align"), "straighten", lambda: self.start("align")
                    )
                    self.job_button(
                        t("dxf.action.levels"), "layers", lambda: self.start("levels")
                    )
            ui.label(
                t("dxf.prep.preview_available")
                if controller.has_preview
                else t("dxf.prep.preview_missing")
            ).classes("sam-muted text-sm")
            for warning in controller.plausibility_warnings:
                _banner(warning, "warning")
            with ui.row().classes("items-end gap-3"):
                scale_input = (
                    ui.number(
                        t("dxf.prep.scale_factor"),
                        value=controller.scale_factor,
                        min=0.0,
                        format="%.6g",
                    )
                    .classes("w-40")
                    .props("outlined dense")
                    .mark("scale-factor")
                )
                ui.button(
                    t("common.apply"),
                    on_click=lambda: self.apply_scale(scale_input.value),
                ).props("flat no-caps").mark("scale-apply")
                scale_source = translate_or(
                    f"dxf.scale_source.{controller.scale_source}",
                    controller.scale_source,
                )
                ui.label(
                    t(
                        "dxf.prep.scale_line",
                        source=scale_source,
                        status=controller.scale_status,
                    )
                ).classes("sam-muted text-sm")
            ui.label(t("dxf.prep.measure_hint")).classes("sam-muted text-xs")
            if indoor:
                alignment = controller.alignment
                if alignment is None:
                    ui.label(t("dxf.prep.alignment_none")).classes("sam-muted text-sm")
                else:
                    with ui.row().classes("items-center gap-4"):
                        ui.label(
                            t(
                                "dxf.prep.alignment",
                                tilt=f"{float(alignment.get('tilt_degrees', 0.0)):.2f}",
                                yaw=f"{float(alignment.get('yaw_degrees', 0.0)):.2f}",
                                method=alignment.get("method", ""),
                            )
                        ).classes("text-sm")
                        ui.switch(
                            t("dxf.prep.align_walls"),
                            value=controller.align_walls,
                            on_change=lambda event: self.set_align_walls(event.value),
                        ).mark("align-walls")

    def apply_scale(self, value: float | None) -> None:
        try:
            self.controller.set_scale_factor(
                float(value) if value is not None else float("nan")
            )
        except ValueError as error:
            ui.notify(str(error), type="negative")
            return
        ui.notify(t("dxf.prep.scale_applied"))
        self.body.refresh()

    def set_align_walls(self, enabled: bool) -> None:
        try:
            self.controller.set_align_walls(bool(enabled))
        except ValueError as error:
            ui.notify(str(error), type="negative")
            return
        self.settings_changed()

    # ------------------------------------------------------------------ side view

    def build_side_view(self) -> None:
        controller = self.controller
        view = controller.state.view
        with ui.card().classes("w-full"):
            ui.label(t("dxf.side.title")).classes("sam-section-title")
            with ui.row().classes("items-end gap-3 w-full"):
                ui.toggle(
                    {"x": t("dxf.side.view_x"), "y": t("dxf.side.view_y")},
                    value=view.get("side_axis", "x"),
                    on_change=lambda event: self.set_side_option(
                        "side_axis", event.value
                    ),
                ).mark("side-axis")
                ui.number(
                    t("dxf.side.slab_center"),
                    value=view.get("slab_center"),
                    on_change=lambda event: self.set_side_option(
                        "slab_center", event.value
                    ),
                ).classes("w-36").props("outlined dense clearable").mark("slab-center")
                ui.number(
                    t("dxf.side.slab_thickness"),
                    value=view.get("slab_thickness"),
                    min=0.0,
                    on_change=lambda event: self.set_side_option(
                        "slab_thickness", event.value
                    ),
                ).classes("w-36").props("outlined dense clearable").mark(
                    "slab-thickness"
                )
                ui.button(
                    t("dxf.side.render"), icon="visibility", on_click=self.render_side
                ).props("flat no-caps").set_enabled(controller.has_preview)
                ui.toggle(
                    {
                        "pan": t("dxf.side.tool_pan"),
                        "add": t("dxf.side.tool_add"),
                        "measure": t("dxf.view.measure"),
                    },
                    value="pan",
                    on_change=lambda event: self.side_canvas.set_tool(event.value)
                    if self.side_canvas
                    else None,
                ).mark("side-tool")
                ui.button(
                    t("dxf.view.fit"),
                    on_click=lambda: self.side_canvas.fit()
                    if self.side_canvas
                    else None,
                ).props("flat no-caps")
            with ui.row().classes("w-full gap-4 no-wrap items-stretch"):
                with ui.element("div").classes("flex-1").style("height:520px"):
                    self.side_canvas = (
                        DxfSideCanvas().classes("w-full h-full").mark("side-canvas")
                    )
                    self.side_canvas.set_levels(controller.available_levels())
                    self.side_canvas.on("level_move", self.on_level_move)
                    self.side_canvas.on("add_level", self.on_add_level)
                    self.side_canvas.on(
                        "measure",
                        lambda event: self.open_measure_dialog(event.args, None),
                    )
                with ui.column().classes("w-96 gap-2"):
                    self.levels_panel()
        self.side_rendered = False

    @ui.refreshable_method
    def levels_panel(self) -> None:
        levels = self.controller.available_levels()
        if not levels:
            ui.label(t("dxf.side.no_levels")).classes("sam-muted text-sm")
            return
        ui.label(t("dxf.side.levels_hint")).classes("sam-muted text-xs")
        for level in sorted(levels, key=lambda item: float(item["floor_z"])):
            level_id = str(level["id"])
            with ui.row().classes("items-center gap-1 no-wrap w-full"):
                ui.checkbox(
                    value=bool(level.get("checked", True)),
                    on_change=lambda event, lid=level_id: self.level_edit(
                        self.controller.set_level_checked, lid, bool(event.value)
                    ),
                ).mark(f"level-check-{level_id}")
                name_input = (
                    ui.input(value=str(level["name"]))
                    .classes("w-16")
                    .props("dense outlined")
                    .mark(f"level-name-{level_id}")
                )
                name_input.on(
                    "blur",
                    lambda _event, lid=level_id, field=name_input: self.rename(
                        lid, field.value
                    ),
                )
                name_input.on(
                    "keydown.enter",
                    lambda _event, lid=level_id, field=name_input: self.rename(
                        lid, field.value
                    ),
                )
                ui.number(
                    t("dxf.side.floor"),
                    value=round(float(level["floor_z"]), 3),
                    format="%.3f",
                    on_change=lambda event, lid=level_id: self.level_edit(
                        self.controller.move_level, lid, floor_z=event.value
                    )
                    if event.value is not None
                    else None,
                ).classes("w-24").props("dense outlined").mark(
                    f"level-floor-{level_id}"
                )
                ui.number(
                    t("dxf.side.ceiling"),
                    value=None
                    if level.get("ceiling_z") is None
                    else round(float(level["ceiling_z"]), 3),
                    format="%.3f",
                    on_change=lambda event, lid=level_id: self.level_edit(
                        self.controller.move_level, lid, ceiling_z=event.value
                    )
                    if event.value is not None
                    else None,
                ).classes("w-24").props("dense outlined").mark(
                    f"level-ceiling-{level_id}"
                )
                ui.button(
                    icon="delete",
                    on_click=lambda lid=level_id: self.level_edit(
                        self.delete_level, lid
                    ),
                ).props("flat dense round color=negative").mark(
                    f"level-delete-{level_id}"
                )

    def delete_level(self, level_id: str) -> None:
        from samcloud.app.components.assistant_panel import forget_level

        self.controller.delete_level(level_id)
        forget_level(self.controller.project_dir, level_id)

    def level_edit(self, action: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        try:
            action(*args, **kwargs)
        except ValueError as error:
            ui.notify(str(error), type="negative")
            return
        self.after_level_change()

    def rename(self, level_id: str, name: str | None) -> None:
        cleaned = (name or "").strip()
        current = next(
            (
                lvl
                for lvl in self.controller.available_levels()
                if lvl["id"] == level_id
            ),
            None,
        )
        if current is None or not cleaned or cleaned == current["name"]:
            return
        self.level_edit(self.controller.rename_level, level_id, cleaned)

    def after_level_change(self) -> None:
        if self.side_canvas is not None:
            self.side_canvas.set_levels(self.controller.available_levels())
        self.levels_panel.refresh()
        targets = self.controller.review_targets()
        if self.review_level not in targets:
            self.review_level = targets[0] if targets else None
            self.review_section.refresh()
        else:
            self.review_level_select.refresh()
        self.settings_changed()

    def on_level_move(self, event: Any) -> None:
        args = event.args or {}
        edge = "floor_z" if args.get("edge") == "floor" else "ceiling_z"
        self.level_edit(
            self.controller.move_level,
            str(args.get("id")),
            **{edge: float(args.get("z"))},
        )

    def on_add_level(self, event: Any) -> None:
        z = float((event.args or {}).get("z"))
        self.level_edit(self.controller.add_level_at, z)

    def set_side_option(self, key: str, value: Any) -> None:
        self.controller.set_view_option(key, value)
        if self.side_rendered:
            self.render_side_later()

    def render_side_later(self) -> None:
        ui.timer(0.0, self.render_side, once=True)

    async def render_side(self) -> None:
        controller = self.controller
        preview = controller.project_dir / "products" / "dxf" / "preview.npz"
        if not preview.is_file():
            ui.notify(t("dxf.side.preview_first"), type="warning")
            return
        view = controller.state.view
        axis = str(view.get("side_axis", "x"))
        scale = controller.scale_factor
        result = await run.io_bound(
            render_side_view,
            preview,
            axis,
            view.get("slab_center"),
            view.get("slab_thickness"),
            controller.state.alignment,
            scale,
        )
        if result is None or self.side_canvas is None:
            return
        png, bounds = result
        self.side_scale = scale
        self.side_rendered = True
        self.side_canvas.set_image(
            encode_png_data_url(png), bounds, "Y" if axis == "x" else "X"
        )
        self.side_canvas.set_levels(controller.available_levels())

    # ------------------------------------------------------------------ measure → scale

    def open_measure_dialog(
        self, args: dict[str, Any], points_scale: float | None
    ) -> None:
        measured = float(args.get("distance", 0.0))
        self.measurement = {
            "p1": args.get("p1"),
            "p2": args.get("p2"),
            "distance": measured,
        }
        with ui.dialog() as dialog, ui.card():
            ui.label(
                t("dxf.measure.measured_distance", distance=f"{measured:.4f}")
            ).classes("text-md")
            real = (
                ui.number(t("dxf.measure.real_distance"), value=None, min=0.0)
                .props("outlined dense autofocus")
                .mark("real-distance")
            )

            def apply() -> None:
                try:
                    factor = self.controller.measure_scale(
                        args["p1"],
                        args["p2"],
                        float(real.value or 0.0),
                        points_scale=points_scale
                        if points_scale is not None
                        else self.side_scale,
                    )
                except (ValueError, KeyError, TypeError) as error:
                    ui.notify(str(error), type="negative")
                    return
                dialog.close()
                ui.notify(t("dxf.measure.scale_applied", factor=f"{factor:.6g}"))
                self.body.refresh()

            with ui.row():
                ui.button(t("dxf.measure.use_for_scale"), on_click=apply).props(
                    "unelevated no-caps"
                ).mark("apply-measure")
                ui.button(t("common.close"), on_click=dialog.close).props(
                    "flat no-caps"
                )
        dialog.open()

    # ------------------------------------------------------------------ review

    def shown_level(self) -> str | None:
        """Storey of the plan view and the downloads (None = the outdoor site, or no storey yet)."""
        if self.controller.mode != "indoor":
            return None
        return self.compute_level or self.controller.default_result_level()

    def shown_plan(self) -> Any:
        """The cached clean plan of :meth:`shown_level`, or None."""
        level = self.shown_level()
        if self.controller.mode == "indoor" and level is None:
            return None
        return self.controller.plan_result(level, "ortho")

    def build_export_card(self) -> None:
        """Export folder and downloads (DXF, IFC); nothing before the first result."""
        controller = self.controller
        level = self.shown_level()
        plan = self.shown_plan()
        published = controller.outdoor_export_files()
        has_ifc = "ifc" in published or (
            (controller.mode != "indoor" or level is not None)
            and bim_ui_data.find_ifc(controller.project_dir, level_key(level)) is not None
        )
        if plan is None and not published and not has_ifc:
            return
        with ui.card().classes("w-full gap-3").mark("export-card"):
            ui.label(t("dxf.result.export_title")).classes("sam-section-title")
            with ui.row().classes("items-center gap-2").mark("outdoor-downloads" if published else "downloads"):
                ui.button(
                    t("dxf.result.open_dxf_folder"),
                    icon="folder_open",
                    on_click=self.open_dxf_folder,
                ).props("flat no-caps")
                ui.button(
                    t("dxf.result.download_dxf"),
                    icon="download",
                    on_click=lambda: self.download_dxf(level),
                ).props("flat no-caps").set_enabled(plan is not None or "dxf" in published)
                ifc_button = (
                    ui.button(
                        t("ifc.card.download"),
                        icon="download",
                        on_click=lambda: self.download_ifc(level),
                    )
                    .props("flat no-caps")
                    .mark("download-ifc")
                )
                ifc_button.set_enabled(has_ifc)
                if not has_ifc:
                    with ifc_button:
                        ui.tooltip(t("ifc.card.download_missing"))

    def build_result_card(self) -> None:
        controller = self.controller
        level = self.shown_level()
        result = self.shown_plan()
        with ui.card().classes("w-full gap-3"):
            ui.label(t("dxf.result.title")).classes("sam-section-title")
            if result is None:
                ui.label(t("dxf.result.placeholder")).classes("sam-muted").mark(
                    "result-placeholder"
                )
                return
            if level is not None:
                ui.label(
                    t("dxf.review.level_option", name=controller.level_label(level))
                ).mark("result-level")
            self.build_result_canvas(result, level)
            with ui.row().classes("items-center gap-2"):
                ui.button(
                    t("dxf.view.save_snapshot"),
                    icon="photo_camera",
                    on_click=lambda: self.save_snapshot("ortho", level),
                ).props("flat no-caps")

    def build_result_canvas(self, result: Any, level: str | None) -> None:
        controller = self.controller
        view = controller.state.view
        background = str(view.get("result_background", "ortho"))
        ortho = controller.ortho_result(level)
        if background == "ortho":
            image = ortho_preview_url(controller, level)
        elif background == "classes":
            image = background_url(controller, level, "classes")
        else:
            image = None
        bounds = ortho.grid.bounds if ortho is not None else result.background.bounds
        self.result_fullscreen = False
        with ui.row().classes("w-full gap-4 no-wrap items-stretch") as result_row:
            self.result_row = result_row
            with (
                ui.element("div")
                .classes("flex-1 relative sam-result-canvas-box")
                .style("height:1280px;min-width:0")
            ):
                self.result_canvas = (
                    DxfReviewCanvas().classes("w-full h-full").mark("result-canvas")
                )
                self.result_canvas.show(
                    payload_url(controller, level, "ortho"), image, bounds
                )
                self.result_canvas.set_opacity(
                    self._result_image_opacity(background), 1.0
                )
                self.result_canvas.set_hidden_layers(sorted(self.hidden_layers))
                self.result_canvas.on(
                    "measure",
                    lambda event: self.on_review_measure(
                        event.args, result.scale_factor
                    ),
                )
                self.result_fullscreen_button = (
                    ui.button(icon="fullscreen", on_click=self.toggle_result_fullscreen)
                    .props("flat round dense color=white")
                    .classes("absolute")
                    .style("top:8px;left:8px;z-index:10;background:rgba(9,19,29,.65)")
                    .mark("result-fullscreen")
                )
                with self.result_fullscreen_button:
                    self.result_fullscreen_tooltip = ui.tooltip(
                        t("dxf.result.fullscreen")
                    )
                ui.keyboard(
                    on_key=self.on_result_key, ignore=["input", "select", "textarea"]
                )
            with ui.column().classes("w-80 gap-2 sam-result-side"):
                with ui.row().classes("items-center gap-2"):
                    ui.button(
                        t("dxf.view.fit"),
                        on_click=lambda: self.result_canvas.fit()
                        if self.result_canvas
                        else None,
                    ).props("flat no-caps")
                    ui.toggle(
                        {"pan": t("dxf.view.pan"), "measure": t("dxf.view.measure")},
                        value="pan",
                        on_change=lambda event: self.result_canvas.set_tool(event.value)
                        if self.result_canvas
                        else None,
                    )
                ui.toggle(
                    {
                        "ortho": t("dxf.view.orthophoto"),
                        "none": t("dxf.result.background_none"),
                        "classes": t("dxf.view.class_colours"),
                    },
                    value=background,
                    on_change=lambda event: self.set_result_background(
                        event.value, level
                    ),
                ).mark("result-background")
                ui.label(t("dxf.result.ortho_opacity")).classes("text-sm")
                self.result_opacity_slider = (
                    ui.slider(
                        min=0,
                        max=100,
                        step=1,
                        value=round(float(view.get("result_image_opacity", 1.0)) * 100),
                        on_change=lambda event: self.set_result_opacity(event.value),
                    )
                    .props("label")
                    .mark("result-image-opacity")
                )
                self.result_opacity_slider.set_enabled(background != "none")
                ui.label(t("dxf.view.layers")).classes("text-sm q-mt-sm")
                for name, status in result.statuses.items():
                    color = ",".join(str(value) for value in _layer_rgb(result, name))
                    with ui.row().classes("items-center gap-2 no-wrap w-full"):
                        ui.element("div").classes("sam-dxf-swatch").style(
                            f"background:rgb({color})"
                        )
                        ui.checkbox(
                            name,
                            value=name not in self.hidden_layers,
                            on_change=lambda event,
                            layer=name: self.toggle_result_layer(
                                layer, bool(event.value)
                            ),
                        ).mark(f"result-layer-{name}")
                        ui.label(str(status.entity_count)).classes("sam-muted text-xs")

    def _result_image_opacity(self, background: str) -> float:
        if background == "none":
            return 1.0
        return max(
            0.0,
            min(
                1.0, float(self.controller.state.view.get("result_image_opacity", 1.0))
            ),
        )

    def set_result_background(self, source: str, level: str | None) -> None:
        self.controller.set_view_option("result_background", source)
        slider = self.result_opacity_slider
        if slider is not None:
            slider.set_enabled(source != "none")
        if self.result_canvas is None:
            return
        if source == "ortho":
            image = ortho_preview_url(self.controller, level)
        elif source == "classes":
            image = background_url(self.controller, level, "classes")
        else:
            image = None
        self.result_canvas.set_image(image)
        self.result_canvas.set_opacity(self._result_image_opacity(source), 1.0)

    def set_result_opacity(self, percent: float | None) -> None:
        """Orthophoto/background opacity of the result view; the DXF is always drawn fully opaque."""
        value = max(0.0, min(1.0, float(percent or 0.0) / 100.0))
        self.controller.set_view_option("result_image_opacity", value)
        if self.result_canvas is not None:
            background = str(
                self.controller.state.view.get("result_background", "ortho")
            )
            self.result_canvas.set_opacity(self._result_image_opacity(background), 1.0)

    def toggle_result_fullscreen(self) -> None:
        self.set_result_fullscreen(not self.result_fullscreen)

    def set_result_fullscreen(self, active: bool) -> None:
        """Expand the result row (canvas + controls) over the viewport with a CSS overlay."""
        row = self.result_row
        if row is None:
            return
        self.result_fullscreen = active
        if active:
            row.classes(add="sam-result-fullscreen")
        else:
            row.classes(remove="sam-result-fullscreen")
        self.result_fullscreen_button.props(
            f"icon={'fullscreen_exit' if active else 'fullscreen'}"
        )
        self.result_fullscreen_tooltip.set_text(
            t("dxf.result.exit_fullscreen") if active else t("dxf.result.fullscreen")
        )

    def on_result_key(self, event: Any) -> None:
        if self.result_fullscreen and event.action.keydown and event.key.escape:
            self.set_result_fullscreen(False)

    def toggle_result_layer(self, layer: str, visible: bool) -> None:
        if visible:
            self.hidden_layers.discard(layer)
        else:
            self.hidden_layers.add(layer)
        if self.result_canvas is not None:
            self.result_canvas.set_hidden_layers(sorted(self.hidden_layers))

    def open_dxf_folder(self) -> None:
        folder = self.controller.project_dir / "products" / "dxf" / "export"
        if not folder.is_dir():
            ui.notify(t("dxf.result.no_export_folder"), type="warning")
            return
        try:
            os.startfile(str(folder))
        except OSError as error:
            ui.notify(
                t("dxf.result.open_dxf_folder_failed", error=error), type="negative"
            )

    def download_dxf(self, level: str | None) -> None:
        target = (
            self.controller.exported_clean_dxf(level)
            if level is not None
            else self.controller.outdoor_export_files().get("dxf")
        )
        if target is None or not target.is_file():
            ui.notify(t("dxf.result.no_clean_dxf"), type="warning")
            return
        ui.download(
            target.read_bytes(), filename=target.name, media_type="application/dxf"
        )

    def download_ifc(self, level: str | None) -> None:
        target = bim_ui_data.find_ifc(self.controller.project_dir, level_key(level))
        if target is None:
            ui.notify(t("ifc.card.no_file"), type="warning")
            return
        ui.download(
            target.read_bytes(), filename=target.name, media_type="application/x-step"
        )

    # ------------------------------------------------------------------ IFC viewer

    # ------------------------------------------------------------------ DXF preview (outdoor)

    def build_dxf_preview_card(self) -> None:
        """Vector (SVG) preview of the published DXF with a layer legend; rebuilt when the DXF is newer.

        Falls back to the zoomable raster preview when the SVG cannot be built."""
        self.dxfp_images: dict[str, ui.element] = {}
        self.dxfp_checks: dict[str, ui.checkbox] = {}
        self.dxfp_vector = False
        self.dxfp_url = None
        self.dxfp_version = None
        with ui.card().classes("w-full gap-3").mark("dxf-preview-card") as card:
            self.dxfp_card = card
            ui.label(t("dxf.dxf_preview.title")).classes("sam-section-title")
            self.dxfp_body = ui.column().classes("w-full gap-2")
            target = self.controller.dxf_preview_path()
            svg = self.controller.dxf_preview_svg_path()
            if target is None or svg is None:
                with self.dxfp_body:
                    ui.label(t("dxf.dxf_preview.empty")).classes("sam-muted").mark(
                        "dxf-preview-empty"
                    )
                return
            dxf = self.controller.outdoor_export_files()["dxf"]
            if (
                dxf_preview.svg_is_fresh(dxf, svg)
                and dxf_preview.load_svg_meta(svg) is not None
            ):
                self.fill_dxf_preview_svg(svg)
            else:
                with self.dxfp_body:
                    with (
                        ui.row()
                        .classes("items-center gap-2")
                        .mark("dxf-preview-spinner")
                    ):
                        ui.spinner(size="md")
                        ui.label(t("dxf.dxf_preview.rendering_svg")).classes(
                            "sam-muted"
                        )
                ui.timer(
                    0.2, lambda: self.render_dxf_preview(dxf, target, svg), once=True
                )

    def reload_dxf_preview(self) -> None:
        """After an assistant update: show the newly published DXF in the preview card without rebuilding the page.

        Nothing happens while the shown SVG is current; a fresh SVG is shown at once, an outdated one is rendered in a
        worker thread first (the old drawing stays visible meanwhile)."""
        if not self.controller.uses_environment_chain:
            return
        card, body = self.dxfp_card, self.dxfp_body
        if card is None or card.is_deleted or body is None or body.is_deleted:
            return
        target = self.controller.dxf_preview_path()
        svg = self.controller.dxf_preview_svg_path()
        dxf = self.controller.outdoor_export_files().get("dxf")
        if target is None or svg is None or dxf is None:
            return
        if (
            dxf_preview.svg_is_fresh(dxf, svg)
            and dxf_preview.load_svg_meta(svg) is not None
        ):
            try:
                version = svg.stat().st_mtime_ns
            except OSError:
                return
            if version == self.dxfp_version:
                return
            body.clear()
            self.fill_dxf_preview_svg(svg)
            return
        with card:
            ui.timer(0.05, lambda: self.render_dxf_preview(dxf, target, svg), once=True)

    async def render_dxf_preview(
        self, dxf: Path, target: Path, svg: Path | None = None
    ) -> None:
        """Build the SVG (raster as fallback) in a worker thread so the UI stays responsive, then show the viewer."""
        if target in _PREVIEW_RENDERING:
            return
        _PREVIEW_RENDERING.add(target)
        vector = False
        try:
            if svg is not None:
                try:
                    await run.io_bound(dxf_preview.render_dxf_svg, dxf, svg)
                    vector = True
                except Exception:  # fall back to the raster preview
                    logging.getLogger(__name__).exception(
                        "SVG preview failed, using the raster preview"
                    )
            if not vector:
                await run.io_bound(dxf_preview.render_dxf_preview, dxf, target)
        except Exception as error:  # a broken DXF must not break the page
            if self.dxfp_body is not None and not self.dxfp_body.is_deleted:
                self.dxfp_body.clear()
                with self.dxfp_body:
                    _banner(t("dxf.dxf_preview.failed", error=error), "error")
            return
        finally:
            _PREVIEW_RENDERING.discard(target)
        if self.dxfp_body is not None and not self.dxfp_body.is_deleted:
            self.dxfp_body.clear()
            if vector and svg is not None:
                self.fill_dxf_preview_svg(svg)
            else:
                self.fill_dxf_preview(target)

    def fill_dxf_preview_svg(self, svg: Path) -> None:
        """The viewer builds canvas paths from the cached SVG's layer groups."""
        meta = dxf_preview.load_svg_meta(svg) or {}
        layers = list(meta.get("layers", []))
        version = svg.stat().st_mtime_ns
        self.dxfp_vector = True
        self.dxfp_images = {}
        self.dxfp_checks = {}
        self.dxfp_version = version
        self.dxfp_url = f"{PREVIEW_ROUTE}/{dxf_preview.SVG_NAME}?v={version}"
        self.build_dxfp_viewer(
            layers,
            meta.get("background", dxf_preview.DEFAULT_BACKGROUND),
            vector=True,
            origin=dxf_preview.svg_origin(meta),
        )
        ui.run_javascript(f"samDxfpLoad('{self.dxfp_view_id}', '{self.dxfp_url}')")
        if self.dxfp_view is not None:
            self.dxfp_view.push()  # the browser redraws the assistant overlay once the SVG is loaded

    def fill_dxf_preview(self, target: Path) -> None:
        """Raster fallback viewer (stack of layer PNGs)."""
        meta = dxf_preview.load_preview_meta(target) or {}
        layers = [item for item in meta.get("layers", []) if item.get("file")]
        version = target.stat().st_mtime_ns
        self.dxfp_vector = False
        self.dxfp_images = {}
        self.dxfp_checks = {}
        self.dxfp_url = None
        self.dxfp_version = None
        self.build_dxfp_viewer(
            layers,
            meta.get("background", dxf_preview.DEFAULT_BACKGROUND),
            vector=False,
            version=version,
        )

    def build_dxfp_viewer(
        self,
        layers: list[dict[str, Any]],
        background: str,
        *,
        vector: bool,
        version: int = 0,
        origin: tuple[float, float] | None = None,
    ) -> None:
        """The preview viewport with its legend.  With the assistant on (outdoor) the vector viewport also forwards clicks
        (``data-sam-pick``, ``data-sam-origin`` = SVG origin in LV95, DOM event ``sampick``); otherwise it is unchanged."""
        self.dxfp_fullscreen = False
        view_id = self.dxfp_view_id
        with self.dxfp_body:
            with ui.row().classes("w-full gap-4 no-wrap items-stretch") as row:
                self.dxfp_row = row
                with (
                    ui.element("div")
                    .classes("flex-1 relative sam-result-canvas-box")
                    .style("height:1040px;min-width:0")
                ):
                    viewport = (
                        ui.element("div")
                        .classes("sam-dxfp w-full h-full")
                        .props(f"id={view_id}")
                        .style(f"background:{background}")
                        .mark("dxf-preview-view")
                    )
                    if vector:
                        viewport.classes("sam-dxfp-svg")
                        viewport.props["aria-label"] = t("dxf.dxf_preview.title")
                        viewport.on(
                            "samdxferror",
                            self.on_dxfp_load_failed,
                            args=["detail"],
                        )
                        if self.dxfp_view is not None and origin is not None:
                            viewport.props["data-sam-pick"] = "1"
                            viewport.props["data-sam-origin"] = json.dumps(
                                [origin[0], origin[1]]
                            )
                            viewport.props["tabindex"] = "-1"
                            viewport.on(
                                "sampick",
                                lambda event, base=origin: self.on_dxfp_pick(
                                    event.args, base
                                ),
                                args=["detail"],
                            )
                    with viewport:
                        if vector:
                            ui.element("div").classes("sam-dxfp-svgbox").mark(
                                "dxf-preview-svg"
                            )
                        else:
                            with ui.element("div").classes("sam-dxfp-stage"):
                                for item in layers:
                                    image = ui.element("img").props(
                                        f'src="{PREVIEW_ROUTE}/{item["file"]}?v={version}" draggable=false'
                                    )
                                    self.dxfp_images[item["name"]] = image
                    self.dxfp_fullscreen_button = (
                        ui.button(
                            icon="fullscreen", on_click=self.toggle_dxfp_fullscreen
                        )
                        .props("flat round dense color=white")
                        .classes("absolute")
                        .style(
                            "top:8px;left:8px;z-index:10;background:rgba(9,19,29,.65)"
                        )
                        .mark("dxf-preview-fullscreen")
                    )
                    with self.dxfp_fullscreen_button:
                        self.dxfp_fullscreen_tooltip = ui.tooltip(
                            t("dxf.result.fullscreen")
                        )
                    ui.keyboard(
                        on_key=self.on_dxfp_key, ignore=["input", "select", "textarea"]
                    )
                with ui.column().classes("w-80 gap-2 sam-result-side"):
                    with ui.row().classes("items-center gap-2"):
                        ui.button(
                            t("dxf.dxf_preview.fit"),
                            on_click=lambda: ui.run_javascript(
                                f"samDxfpFit('{view_id}')"
                            ),
                        ).props("flat no-caps").mark("dxf-preview-fit")
                        ui.button(
                            t("dxf.dxf_preview.all"),
                            on_click=lambda: self.set_all_dxfp_layers(True),
                        ).props("flat no-caps").mark("dxf-preview-all")
                        ui.button(
                            t("dxf.dxf_preview.none"),
                            on_click=lambda: self.set_all_dxfp_layers(False),
                        ).props("flat no-caps").mark("dxf-preview-none")
                    ui.label(t("dxf.dxf_preview.hint")).classes("sam-muted text-xs")
                    ui.label(t("dxf.dxf_preview.layers")).classes("text-sm")
                    for item in layers:
                        name = item["name"]
                        with ui.row().classes("items-center gap-2 no-wrap w-full"):
                            ui.element("div").classes("sam-dxf-swatch").style(
                                f"background:{item['color']}"
                            )
                            self.dxfp_checks[name] = ui.checkbox(
                                name,
                                value=True,
                                on_change=lambda event,
                                layer=name: self.toggle_dxfp_layer(
                                    layer, bool(event.value)
                                ),
                            ).mark(f"dxf-preview-layer-{name}")
                            ui.label(str(item["count"])).classes("sam-muted text-xs")

    def on_dxfp_load_failed(self, event: Any) -> None:
        """The browser could not load or read the vector drawing: tell the user instead of showing an empty frame."""
        args = event.args if isinstance(event.args, dict) else {}
        detail = args.get("detail", args)
        message = str(detail.get("message", "")) if isinstance(detail, dict) else ""
        logging.getLogger(__name__).warning("DXF preview failed to load: %s", message)
        body = self.dxfp_body
        if body is None or body.is_deleted:
            return
        body.clear()
        with body:
            _banner(t("dxf.dxf_preview.failed", error=message), "error").mark(
                "dxf-preview-failed"
            )

    def on_dxfp_pick(
        self, args: Any, origin: tuple[float, float] | None = None
    ) -> None:
        """A click in the DXF preview (assistant on): LV95 E/N (from the browser, or from the SVG coordinates) -> panel."""
        detail = args.get("detail", args) if isinstance(args, dict) else {}
        if not isinstance(detail, dict) or self.assistant is None:
            return
        try:
            if detail.get("e") is not None and detail.get("n") is not None:
                e, n = float(detail["e"]), float(detail["n"])
            elif origin is not None:
                e, n = dxf_preview.svg_to_dxf(
                    origin, float(detail["sx"]), float(detail["sy"])
                )
            else:
                return
        except (KeyError, TypeError, ValueError):
            ui.notify(t("assistant.panel.pick_failed"), type="warning")
            return
        self.assistant.on_preview_pick(e, n, bool(detail.get("ctrl")))

    def toggle_dxfp_layer(self, layer: str, visible: bool) -> None:
        if self.dxfp_vector:
            ui.run_javascript(
                f"samDxfpLayer('{self.dxfp_view_id}', {json.dumps(layer)}, {'true' if visible else 'false'})"
            )
            return
        image = self.dxfp_images.get(layer)
        if image is not None:
            image.set_visibility(visible)

    def set_all_dxfp_layers(self, visible: bool) -> None:
        for box in self.dxfp_checks.values():
            box.value = visible  # the checkbox handler toggles the layer

    def toggle_dxfp_fullscreen(self) -> None:
        row = self.dxfp_row
        if row is None:
            return
        self.dxfp_fullscreen = not self.dxfp_fullscreen
        if self.dxfp_fullscreen:
            row.classes(add="sam-result-fullscreen")
        else:
            row.classes(remove="sam-result-fullscreen")
        self.dxfp_fullscreen_button.props(
            f"icon={'fullscreen_exit' if self.dxfp_fullscreen else 'fullscreen'}"
        )
        self.dxfp_fullscreen_tooltip.set_text(
            t("dxf.result.exit_fullscreen")
            if self.dxfp_fullscreen
            else t("dxf.result.fullscreen")
        )

    def on_dxfp_key(self, event: Any) -> None:
        if self.dxfp_fullscreen and event.action.keydown and event.key.escape:
            self.toggle_dxfp_fullscreen()

    @ui.refreshable_method
    def build_ifc_card(self) -> None:
        controller = self.controller
        level = self.compute_level if controller.mode == "indoor" else None
        own_key = (
            None if controller.mode == "indoor" and level is None else level_key(level)
        )
        choice = getattr(self, "ifc_choice", None)
        assistant_storey = (
            str(self.assistant.level_id)
            if self.assistant is not None and controller.mode == "indoor"
            else None
        )
        with ui.card().classes("w-full gap-3").mark("ifc-card") as card:
            ui.label(t("ifc.card.title")).classes("sam-section-title")
            with ui.column().classes("w-full") as loading:
                ui.label(t("ifc.viewer.loading"))
                ui.linear_progress(show_value=False).props("indeterminate")
            ui.timer(0, lambda: fill_card(), once=True)

        async def fill_card() -> None:
            try:
                assets = await run.io_bound(
                    load_ifc_assets,
                    controller.project_dir,
                    own_key,
                    choice,
                    assistant_storey,
                )
            except Exception as error:
                LOGGER.exception("Could not prepare the IFC viewer")
                if not card.is_deleted:
                    loading.clear()
                    with loading:
                        ui.label(t("ifc.viewer.load_failed", error=str(error)))
                return
            if assets is None or card.is_deleted:
                return
            loading.set_visibility(False)
            key = assets.key
            if key is None:
                ui.label(t("ifc.card.empty")).classes("sam-muted").mark("ifc-empty")
                return
            if assets.has_building:
                options = {bim_ui_data.BUILDING_KEY: t("ifc.card.building")}
                if own_key is not None:
                    # compute_level is the level id (str); show the storey name
                    names = (
                        {
                            str(item["id"]): str(item.get("name") or item["id"])
                            for item in controller.available_levels()
                        }
                        if level is not None
                        else {}
                    )
                    options[own_key] = (
                        names.get(str(level), getattr(level, "name", own_key))
                        if level is not None
                        else own_key
                    )
                ui.select(
                    options,
                    value=key,
                    label=t("ifc.card.source"),
                    on_change=lambda event: self.set_ifc_choice(event.value),
                ).classes("w-72").mark("ifc-source")
            data, config = assets.data, assets.config
            if not config:
                ui.label(t("ifc.card.empty")).classes("sam-muted").mark("ifc-empty")
                return
            by_node, counts, outdoor = (
                config["by_node"],
                config["counts"],
                config["outdoor"],
            )
            self.ifc_hidden = set(config["hidden"])
            self.ifc_checks: dict[str, ui.checkbox] = {}
            self.ifc_hidden_storeys: set[str] = set()
            self.ifc_storey_checks: dict[str, ui.checkbox] = {}
            if assets.stale:
                _banner(t("ifc.card.stale"), "warning").mark("ifc-stale")
            if assets.site_problem:
                _banner(t("dxf.job.site_problem", error=assets.site_problem), "warning").mark("ifc-site-problem")
            if isinstance(assets.failures, int):
                ui.label(t("ifc.card.qa_failures", count=assets.failures)).classes(
                    "sam-muted text-sm"
                ).mark("ifc-qa")
            self.ifc_fullscreen = False
            with ui.row().classes("w-full gap-4 no-wrap items-stretch") as ifc_row:
                self.ifc_row = ifc_row
                with (
                    ui.element("div")
                    .classes("flex-1 relative sam-result-canvas-box")
                    .style("height:1040px;min-width:0")
                ):
                    self.ifc_viewer = (
                        IfcViewer().classes("w-full h-full").mark("ifc-viewer")
                    )
                    self.ifc_viewer.show(
                        assets.url,
                        by_node,
                        config["storey_by_node"],
                    )
                    self.ifc_viewer.set_category_colors(config["colors"])
                    self.ifc_viewer.set_hidden_classes(self.ifc_hidden)
                    self.ifc_viewer.on(
                        "pick", lambda event: self.on_ifc_pick(event.args, key)
                    )
                    self.ifc_viewer.on(
                        "ready", lambda event: self.on_ifc_ready(event.args)
                    )
                    if (
                        self.assistant is not None and key != bim_ui_data.BUILDING_KEY
                    ):  # the assistant edits one level
                        self.assistant.attach_viewer(self.ifc_viewer, data)
                    elif self.assistant is not None and controller.mode == "indoor":
                        # building view: the assistant still edits its storey; the storey's props give the model frame
                        self.assistant.attach_viewer(
                            self.ifc_viewer, assets.storey_data or data
                        )
                    self.ifc_fullscreen_button = (
                        ui.button(
                            icon="fullscreen", on_click=self.toggle_ifc_fullscreen
                        )
                        .props("flat round dense color=white")
                        .classes("absolute")
                        .style(
                            "top:8px;left:8px;z-index:10;background:rgba(9,19,29,.65)"
                        )
                        .mark("ifc-fullscreen")
                    )
                    with self.ifc_fullscreen_button:
                        self.ifc_fullscreen_tooltip = ui.tooltip(
                            t("dxf.result.fullscreen")
                        )
                with ui.column().classes("w-80 gap-2 sam-result-side"):
                    with ui.row().classes("items-center gap-2"):
                        ui.button(
                            t("ifc.viewer.fit"),
                            on_click=lambda: self.ifc_viewer.fit()
                            if self.ifc_viewer
                            else None,
                        ).props("flat no-caps")
                        ui.button(
                            t("ifc.panel.all"),
                            on_click=lambda: self.set_all_ifc_categories(True),
                        ).props("flat no-caps").mark("ifc-all")
                        ui.button(
                            t("ifc.panel.none"),
                            on_click=lambda: self.set_all_ifc_categories(False),
                        ).props("flat no-caps").mark("ifc-none")
                    ui.label(t("ifc.panel.types")).classes("text-sm")
                    for name, count in counts.items():
                        with ui.row().classes("items-center gap-2 no-wrap w-full"):
                            if name in config["colors"]:
                                ui.element("div").classes("sam-dxf-swatch").style(
                                    f"background:{config['colors'][name]}"
                                )
                            self.ifc_checks[name] = ui.checkbox(
                                ifc_category_label(name, outdoor),
                                value=name not in self.ifc_hidden,
                                on_change=lambda event,
                                category=name: self.toggle_ifc_category(
                                    category, bool(event.value)
                                ),
                            ).mark(f"ifc-class-{name}")
                            ui.label(str(count)).classes("sam-muted text-xs")
                    if (
                        len(config["storeys"]) > 1
                    ):  # one storey: nothing to filter, panel hidden
                        with ui.row().classes("items-center gap-2 q-mt-sm"):
                            ui.label(t("ifc.panel.storeys")).classes("text-sm")
                            ui.button(
                                t("ifc.panel.storeys_all"),
                                on_click=lambda: self.set_all_ifc_storeys(True),
                            ).props("flat dense no-caps").mark("ifc-storeys-all")
                            ui.button(
                                t("ifc.panel.storeys_none"),
                                on_click=lambda: self.set_all_ifc_storeys(False),
                            ).props("flat dense no-caps").mark("ifc-storeys-none")
                        for storey in reversed(config["storeys"]):  # top storey first
                            with ui.row().classes("items-center gap-2 no-wrap w-full"):
                                self.ifc_storey_checks[storey["name"]] = ui.checkbox(
                                    storey["name"],
                                    value=True,
                                    on_change=lambda event,
                                    name=storey["name"]: self.toggle_ifc_storey(
                                        name, bool(event.value)
                                    ),
                                ).mark(f"ifc-storey-{storey['name']}")
                                ui.label(str(storey["count"])).classes(
                                    "sam-muted text-xs"
                                )
                    ui.label(t("ifc.panel.section")).classes("text-sm q-mt-sm")
                    self.ifc_section_label = ui.label(
                        t("ifc.panel.section_off")
                    ).classes("sam-muted text-xs")
                    self.ifc_section_slider = (
                        ui.slider(
                            min=0.0,
                            max=3.0,
                            step=0.05,
                            value=1.2,
                            on_change=lambda event: self.set_ifc_section(event.value),
                        )
                        .props('label label-value="1.20 m"')
                        .mark("ifc-section")
                    )
                    self.ifc_section_slider.set_enabled(
                        False
                    )  # greyed out until the section switch is on
                    self.ifc_section_switch = ui.switch(
                        t("ifc.panel.section"),
                        value=False,
                        on_change=lambda event: self.set_ifc_section(
                            self.ifc_section_slider.value
                        ),
                    ).mark("ifc-section-on")
                    with ui.row().classes(
                        "w-full items-center justify-between no-wrap q-mt-sm"
                    ):
                        ui.label(t("ifc.props.title")).classes("text-sm")
                        ui.switch(
                            t("ifc.props.show_all"),
                            value=False,
                            on_change=lambda event: self.set_ifc_show_all(
                                bool(event.value)
                            ),
                        ).props("dense").classes("text-xs").mark("ifc-props-all")
                    self.ifc_props_box = (
                        ui.column()
                        .classes("gap-1 w-full")
                        .style("max-height:600px;overflow-y:auto;padding-right:6px")
                        .mark("ifc-props")
                    )
                    self.ifc_show_all = False
                    self.ifc_picked: str | None = None
                    self.ifc_key = key
                    self.ifc_data = data
                    self.show_ifc_properties(None, key)
            ui.keyboard(on_key=self.on_ifc_key, ignore=["input", "select", "textarea"])

    def set_ifc_choice(self, choice: str | None) -> None:
        """IFC viewer source picked by the user (building or the current level); rebuilds the IFC card only."""
        if choice == getattr(self, "ifc_choice", None) or choice == getattr(
            self, "ifc_key", None
        ):
            self.ifc_choice = self.shared.ifc_choice = choice
            return
        self.ifc_choice = self.shared.ifc_choice = choice
        self.ifc_viewer = None
        self.build_ifc_card.refresh()

    def toggle_ifc_category(self, category: str, visible: bool) -> None:
        if visible:
            self.ifc_hidden.discard(category)
        else:
            self.ifc_hidden.add(category)
        if self.ifc_viewer is not None:
            self.ifc_viewer.set_hidden_classes(self.ifc_hidden)

    def set_all_ifc_categories(self, visible: bool) -> None:
        self.ifc_hidden = set() if visible else set(self.ifc_checks)
        for box in self.ifc_checks.values():
            box.value = visible
        if self.ifc_viewer is not None:
            self.ifc_viewer.set_hidden_classes(self.ifc_hidden)

    def toggle_ifc_storey(self, storey: str, visible: bool) -> None:
        if visible:
            self.ifc_hidden_storeys.discard(storey)
        else:
            self.ifc_hidden_storeys.add(storey)
        if self.ifc_viewer is not None:
            self.ifc_viewer.set_hidden_storeys(self.ifc_hidden_storeys)

    def set_all_ifc_storeys(self, visible: bool) -> None:
        self.ifc_hidden_storeys = set() if visible else set(self.ifc_storey_checks)
        for box in self.ifc_storey_checks.values():
            box.value = visible
        if self.ifc_viewer is not None:
            self.ifc_viewer.set_hidden_storeys(self.ifc_hidden_storeys)

    def set_ifc_section(self, height: float | None) -> None:
        """Horizontal section: the slider height while the section switch is on, otherwise no clipping."""
        self.ifc_section_slider.set_enabled(bool(self.ifc_section_switch.value))
        if height is not None:
            height = round(float(height), 2)
            self.ifc_section_slider.props(f'label-value="{height:.2f} m"')
        if not self.ifc_section_switch.value:
            height = None
        if height is None:
            self.ifc_section_label.set_text(t("ifc.panel.section_off"))
        else:
            self.ifc_section_label.set_text(
                t("ifc.panel.section_height", height=f"{height:.2f}")
            )
        if self.ifc_viewer is not None:
            self.ifc_viewer.set_clip_height(height)

    def on_ifc_ready(self, args: dict[str, Any]) -> None:
        """Fit the section slider to the model's height range once the GLB is loaded."""
        low = float(args.get("min_height", 0.0))
        high = float(args.get("max_height", low + 3.0))
        if high <= low:
            return
        # numeric props (a "min=0.0" string prop makes Quasar call toFixed on a string)
        self.ifc_section_slider.props["min"] = round(low, 3)
        self.ifc_section_slider.props["max"] = round(high, 3)
        self.ifc_section_slider.update()
        self.ifc_section_slider.value = round(min(high, low + 1.2), 2)

    def on_ifc_pick(self, args: dict[str, Any], key: str) -> None:
        global_id = args.get("global_id")
        self.show_ifc_properties(str(global_id) if global_id else None, key)

    def set_ifc_show_all(self, show_all: bool) -> None:
        self.ifc_show_all = show_all
        self.show_ifc_properties(self.ifc_picked, self.ifc_key)

    def show_ifc_properties(self, global_id: str | None, key: str) -> None:
        """Fill the property panel from props.json: name, class, type, opening details and property sets.

        Only name, class, type, dimensions (Qto_*), SAMcloud_Scan and Pset_*Common are shown by default;
        the "show all" switch adds the internal sets (Raumlot_*, Lining, Panel ...).
        """
        self.ifc_picked = global_id
        box = self.ifc_props_box
        box.clear()
        with box:
            if global_id is None:
                ui.label(t("ifc.props.none")).classes("sam-muted text-xs")
                return
            info = (self.ifc_data.get("elements") or {}).get(global_id)
            if not isinstance(info, dict):
                ui.label(t("ifc.props.unknown")).classes("sam-muted text-xs")
                return
            self._property_rows(
                [
                    (t("ifc.props.name"), element_display_name(info)),
                    (t("ifc.props.class"), info.get("ifc_class")),
                    (t("ifc.props.type"), info.get("predefined_type")),
                    (t("ifc.props.storey"), info.get("storey")),
                    (t("ifc.props.id"), global_id),
                ]
            )
            details = bim_ui_data.opening_details(info)
            if details:
                self._opening_detail_rows(details)
            for pset, values in bim_ui_data.visible_psets(info, self.ifc_show_all):
                ui.label(str(pset)).classes("text-xs q-mt-xs").style("font-weight:600")
                if isinstance(values, dict):
                    self._property_rows(list(values.items()))

    @staticmethod
    def _opening_detail_rows(details: dict[str, Any]) -> None:
        """Window / door summary: width, height, sill (BRH), head (STH), mullions, glazed."""
        ui.label(t("ifc.props.opening")).classes("text-xs q-mt-xs").style(
            "font-weight:600"
        )
        rows: list[tuple[Any, Any]] = []
        for key, label in (
            ("width", "ifc.props.width"),
            ("height", "ifc.props.height"),
            ("sill", "ifc.props.sill"),
            ("head", "ifc.props.head"),
        ):
            if key in details:
                rows.append(
                    (t(label), t("ifc.props.metres", value=f"{details[key]:.2f}"))
                )
        if "mullions" in details:
            rows.append((t("ifc.props.mullions"), str(details["mullions"])))
        if "glazed" in details:
            rows.append(
                (
                    t("ifc.props.glazed"),
                    t("ifc.props.yes") if details["glazed"] else t("ifc.props.no"),
                )
            )
        if "hinge" in details:
            rows.append(
                (t("ifc.props.hinge"), t(f"ifc.props.hinge_{details['hinge']}"))
            )
        if "swing" in details:
            rows.append((t("ifc.props.swing"), str(details["swing"])))
        if "leaf_angle" in details:
            rows.append((t("ifc.props.leaf_angle"), f"{details['leaf_angle']:.0f} deg"))
        DxfPage._property_rows(rows)

    @staticmethod
    def _property_rows(rows: list[tuple[Any, Any]]) -> None:
        for label, value in rows:
            if value is None or value == "":
                continue
            with ui.row().classes("w-full no-wrap gap-2 items-baseline"):
                ui.label(str(label)).classes("sam-muted text-xs").style(
                    "flex:0 0 42%;min-width:0;overflow-wrap:anywhere"
                )
                ui.label(str(value)).classes("text-xs").style(
                    "flex:1;min-width:0;overflow-wrap:anywhere"
                )

    def toggle_ifc_fullscreen(self) -> None:
        self.set_ifc_fullscreen(not self.ifc_fullscreen)

    def set_ifc_fullscreen(self, active: bool) -> None:
        row = self.ifc_row
        if row is None:
            return
        self.ifc_fullscreen = active
        if active:
            row.classes(add="sam-result-fullscreen")
        else:
            row.classes(remove="sam-result-fullscreen")
        self.ifc_fullscreen_button.props(
            f"icon={'fullscreen_exit' if active else 'fullscreen'}"
        )
        self.ifc_fullscreen_tooltip.set_text(
            t("dxf.result.exit_fullscreen") if active else t("dxf.result.fullscreen")
        )

    def on_ifc_key(self, event: Any) -> None:
        if self.ifc_fullscreen and event.action.keydown and event.key.escape:
            self.set_ifc_fullscreen(False)

    def build_review_section(self) -> None:
        self.review_section()

    @ui.refreshable_method
    def review_section(self) -> None:
        controller = self.controller
        with ui.card().classes("w-full"):
            ui.label(t("dxf.review.title")).classes("sam-section-title")
            ui.label(
                t(
                    "dxf.review.summary",
                    project=controller.project_name,
                    mode=_mode_label(controller.mode),
                    profile=controller.profile or t("dxf.header.not_set"),
                    scale=controller.scale_status,
                )
            ).classes("sam-muted text-sm")
            with ui.row().classes("items-center gap-3"):
                self.review_level_select()
                self.job_button(
                    t("dxf.action.generate"),
                    "auto_fix_high",
                    lambda: self.start("generate", self.review_level),
                    enabled=controller.mode != "indoor"
                    or self.review_level is not None,
                )
            self.review_status()
            result = (
                controller.plan_result(self.review_level, controller.state.plan_variant)
                if (controller.mode != "indoor" or self.review_level)
                else None
            )
            if controller.mode == "indoor" and self.review_level is None:
                ui.label(t("dxf.review.no_levels")).classes("sam-muted")
            elif result is None:
                no_cache = (
                    t("dxf.review.no_cache_ortho")
                    if controller.state.plan_variant == "ortho"
                    else t("dxf.review.no_cache_pointcloud")
                )
                ui.label(no_cache).classes("sam-muted").mark("no-cache")
            else:
                self.build_review_canvas(result)
            self.build_review_settings()

    @ui.refreshable_method
    def review_level_select(self) -> None:
        controller = self.controller
        if controller.mode == "indoor":
            options = {
                str(level["id"]): t("dxf.review.level_option", name=level["name"])
                for level in controller.checked_levels()
            }
            ui.select(
                options,
                label=t("dxf.review.level_label"),
                value=self.review_level if self.review_level in options else None,
                on_change=lambda event: self.switch_level(event.value),
            ).classes("w-48").props("outlined dense").mark("review-level")
        else:
            ui.label(t("dxf.review.site_plan")).classes("text-sm")

    def switch_level(self, level_id: str | None) -> None:
        if level_id == self.review_level:
            return
        self.review_level = level_id
        self.hidden_layers = set()
        self.review_section.refresh()
        self.apply_busy(self.controller.is_running())

    def build_review_canvas(self, result: Any) -> None:
        controller = self.controller
        view = controller.state.view
        level = self.review_level
        has_rgb = controller.background_path(level, "rgb") is not None
        source = str(view.get("image_source", "rgb"))
        if source == "rgb" and not has_rgb:
            source = "classes"
        ortho = controller.ortho_result(level)
        compare = bool(view.get("compare_plans", False))
        use_ortho = (
            controller.background_source == "ortho" or compare
        ) and ortho is not None
        image = (
            ortho_preview_url(controller, level)
            if use_ortho
            else background_url(controller, level, source)
        )
        bounds = ortho.grid.bounds if use_ortho else result.background.bounds
        variant = controller.state.plan_variant
        primary_variant = "pointcloud" if compare else variant
        compare_variant = "ortho" if compare else None
        primary_result = controller.plan_result(level, primary_variant)
        compare_result = (
            controller.plan_result(level, compare_variant) if compare_variant else None
        )
        if primary_result is None:
            return
        with ui.row().classes("w-full gap-4 no-wrap items-stretch"):
            with ui.element("div").classes("flex-1").style("height:1280px"):
                self.review_canvas = (
                    DxfReviewCanvas().classes("w-full h-full").mark("review-canvas")
                )
                self.review_canvas.show(
                    payload_url(controller, level, primary_variant),
                    image,
                    bounds,
                    payload_url(controller, level, compare_variant)
                    if compare_result is not None and compare_variant
                    else None,
                )
                primary_opacity = (
                    float(view.get("pointcloud_opacity", 1.0))
                    if compare
                    else float(view.get("dxf_opacity", 1.0))
                )
                self.review_canvas.set_opacity(
                    float(view.get("image_opacity", 1.0)), primary_opacity
                )
                self.review_canvas.set_compare_opacity(
                    float(view.get("clean_opacity", 1.0))
                )
                self.review_canvas.set_hidden_layers(sorted(self.hidden_layers))
                self.review_canvas.on(
                    "measure",
                    lambda event: self.on_review_measure(
                        event.args, result.scale_factor
                    ),
                )
            with ui.column().classes("w-80 gap-2"):
                with ui.row().classes("items-center gap-2"):
                    ui.toggle(
                        {"pan": t("dxf.view.pan"), "measure": t("dxf.view.measure")},
                        value="pan",
                        on_change=lambda event: self.review_canvas.set_tool(event.value)
                        if self.review_canvas
                        else None,
                    ).mark("review-tool")
                    ui.button(
                        t("dxf.view.fit"),
                        on_click=lambda: self.review_canvas.fit()
                        if self.review_canvas
                        else None,
                    ).props("flat no-caps")
                ui.toggle(
                    {"rgb": "RGB", "classes": t("dxf.view.class_colours")},
                    value=source,
                    on_change=lambda event: self.set_image_source(event.value),
                ).mark("image-source").set_enabled(has_rgb)
                ui.label(t("dxf.review.image_opacity")).classes("text-sm")
                ui.slider(
                    min=0,
                    max=100,
                    step=1,
                    value=round(float(view.get("image_opacity", 1.0)) * 100),
                    on_change=lambda event: self.set_opacity(
                        "image_opacity", event.value
                    ),
                ).props("label").mark("image-opacity")
                ui.label(t("dxf.review.dxf_opacity")).classes("text-sm")
                ui.slider(
                    min=0,
                    max=100,
                    step=1,
                    value=round(float(view.get("dxf_opacity", 1.0)) * 100),
                    on_change=lambda event: self.set_opacity(
                        "dxf_opacity", event.value
                    ),
                ).props("label").mark("dxf-opacity")
                self.measure_label = ui.label("").classes("text-sm")
                ui.label(t("dxf.view.layers")).classes("text-sm q-mt-sm")
                for name, status in result.statuses.items():
                    color = ",".join(str(value) for value in _layer_rgb(result, name))
                    with ui.row().classes("items-center gap-2 no-wrap w-full"):
                        ui.element("div").classes("sam-dxf-swatch").style(
                            f"background:rgb({color})"
                        )
                        ui.checkbox(
                            name,
                            value=name not in self.hidden_layers,
                            on_change=lambda event, layer=name: self.toggle_layer(
                                layer, bool(event.value)
                            ),
                        ).mark(f"layer-{name}")
                        ui.label(str(status.entity_count)).classes("sam-muted text-xs")
                    if status.state != "ok" and status.reason:
                        ui.label(
                            f"{translate_or(f'dxf.layer_state.{status.state}', status.state)}: {status.reason}"
                        ).classes("sam-muted text-xs q-ml-lg")

    def set_image_source(self, source: str) -> None:
        self.controller.set_view_option("image_source", source)
        if self.review_canvas is not None:
            self.review_canvas.set_image(
                background_url(self.controller, self.review_level, source)
            )

    def set_opacity(self, key: str, percent: float | None) -> None:
        value = max(0.0, min(1.0, float(percent or 0.0) / 100.0))
        self.controller.set_view_option(key, value)
        view = self.controller.state.view
        if self.review_canvas is not None:
            self.review_canvas.set_opacity(
                float(view.get("image_opacity", 1.0)),
                float(view.get("dxf_opacity", 1.0)),
            )

    def set_compare_opacity(self, key: str, percent: float | None, clean: bool) -> None:
        """Persist one compare-overlay opacity and update only that canvas layer."""
        value = max(0.0, min(1.0, float(percent or 0.0) / 100.0))
        self.controller.set_view_option(key, value)
        if self.review_canvas is not None:
            if clean:
                self.review_canvas.set_compare_opacity(value)
            else:
                self.review_canvas.set_opacity(
                    float(self.controller.state.view.get("image_opacity", 1.0)), value
                )

    def toggle_layer(self, layer: str, visible: bool) -> None:
        if visible:
            self.hidden_layers.discard(layer)
        else:
            self.hidden_layers.add(layer)
        if self.review_canvas is not None:
            self.review_canvas.set_hidden_layers(sorted(self.hidden_layers))

    def on_review_measure(self, args: dict[str, Any], points_scale: float) -> None:
        distance = float((args or {}).get("distance", 0.0))
        if self.measure_label is not None and not self.measure_label.is_deleted:
            self.measure_label.set_text(
                t("dxf.review.measured", distance=f"{distance:.3f}")
            )
        self.open_measure_dialog(args or {}, points_scale)

    @ui.refreshable_method
    def review_status(self) -> None:
        controller = self.controller
        level = self.review_level
        if controller.mode == "indoor" and level is None:
            return
        if controller.is_stale(level):
            _banner(t("dxf.review.stale")).mark("review-stale")
        ortho_status = controller.ortho_status(level)
        segment_status = controller.segment_status(level)
        clean_status = controller.plan_status(level, "ortho")
        selected_variant = controller.state.plan_variant
        colours = {"missing": "grey", "ok": "positive", "stale": "warning"}
        with ui.row().classes("items-center gap-3"):
            ui.toggle(
                {
                    "local": t("dxf.review.coords_local"),
                    "original": t("dxf.review.coords_original"),
                },
                value=str(controller.state.view.get("coordinates", "local")),
                on_change=lambda event: controller.set_view_option(
                    "coordinates", event.value
                ),
            ).mark("coordinates")
            ui.select(
                {
                    "pointcloud": t("dxf.review.variant_pointcloud"),
                    "ortho": t("dxf.review.variant_ortho"),
                },
                label=t("dxf.review.plan_variant"),
                value=selected_variant,
                on_change=lambda event: self.set_plan_variant(event.value),
            ).classes("w-56").props("outlined dense").mark("plan-variant")
            ui.switch(
                t("dxf.review.compare_plans"),
                value=bool(controller.state.view.get("compare_plans", False)),
                on_change=lambda event: self.set_compare_mode(bool(event.value)),
            ).mark("compare-plans")
        with ui.row().classes("items-center gap-3 w-full no-wrap"):
            self.job_button(
                t("dxf.review.build_ortho"),
                "satellite_alt",
                lambda: self.start("ortho", level),
                enabled=controller.mode != "indoor" or level is not None,
            ).mark("ortho-build")
            ui.chip(
                t("dxf.review.chip_ortho", status=_cache_status_label(ortho_status)),
                color=colours[ortho_status],
                text_color="white",
            ).mark("ortho-status")
            source_options = {
                "pointcloud": t("dxf.review.source_pointcloud"),
                "sam3": "SAM3",
                "combined": t("dxf.review.source_combined"),
            }
            if controller.mode != "indoor":
                source_options["flurseg"] = "FlurSeg"
            ui.select(
                source_options,
                label=t("dxf.review.segmentation_model"),
                value=controller.state.segment_source,
                on_change=lambda event: self.set_segment_source(event.value),
            ).classes("w-52").props("outlined dense").mark("segment-source")
            self.job_button(
                t("dxf.review.segment"),
                "category",
                lambda: self.start("segment", level),
                enabled=ortho_status == "ok",
            ).mark("segment-build")
            ui.chip(
                t(
                    "dxf.review.chip_segment",
                    status=_cache_status_label(segment_status),
                ),
                color=colours[segment_status],
                text_color="white",
            ).mark("segment-status")
            self.job_button(
                t("dxf.review.generate_clean"),
                "architecture",
                lambda: self.start("clean_plan", level),
                enabled=segment_status == "ok",
            ).mark("clean-plan-build")
            ui.chip(
                t("dxf.review.chip_clean", status=_cache_status_label(clean_status)),
                color=colours[clean_status],
                text_color="white",
            ).mark("clean-plan-status")
            self.job_button(
                t("dxf.action.export"),
                "download",
                lambda: self.start("export", level),
                enabled=controller.export_enabled(level, selected_variant),
            ).mark("export")
            export_status = controller.plan_status(level, selected_variant)
            ui.chip(
                t("dxf.review.chip_export", status=_cache_status_label(export_status)),
                color=colours[export_status],
                text_color="white",
            ).mark("export-status")
            if controller.mode == "indoor":
                self.job_button(
                    t("dxf.review.export_all"),
                    "download_for_offline",
                    lambda: self.start("export", None),
                    enabled=all(
                        controller.export_enabled(target, selected_variant)
                        for target in controller.review_targets()
                    ),
                ).mark("export-all")
            ui.button(
                t("dxf.view.save_snapshot"),
                icon="photo_camera",
                on_click=self.save_snapshot,
            ).props("flat no-caps").set_enabled(
                controller.cached_result(level) is not None
            )
        if bool(controller.state.view.get("compare_plans", False)):
            with ui.row().classes("items-center gap-3"):
                ui.label(t("dxf.review.pointcloud_overlay_opacity")).classes("text-sm")
                ui.slider(
                    min=0,
                    max=100,
                    step=1,
                    value=round(
                        float(controller.state.view.get("pointcloud_opacity", 1.0))
                        * 100
                    ),
                    on_change=lambda event: self.set_compare_opacity(
                        "pointcloud_opacity", event.value, False
                    ),
                ).props("label").mark("compare-pointcloud-opacity")
                ui.label(t("dxf.review.clean_overlay_opacity")).classes("text-sm")
                ui.slider(
                    min=0,
                    max=100,
                    step=1,
                    value=round(
                        float(controller.state.view.get("clean_opacity", 1.0)) * 100
                    ),
                    on_change=lambda event: self.set_compare_opacity(
                        "clean_opacity", event.value, True
                    ),
                ).props("label").mark("compare-clean-opacity")
        with ui.row().classes("items-center gap-3"):
            has_ortho = controller.ortho_result(level) is not None
            ui.toggle(
                {"topview": t("dxf.review.topview"), "ortho": t("dxf.view.orthophoto")},
                value=controller.background_source,
                on_change=lambda event: self.set_background_source(event.value),
            ).mark("ortho-background").set_enabled(has_ortho)
            self.ortho_link(
                t("dxf.review.link_jpg8000"), "jpg8000", level, "ortho-link-jpg8000"
            )
            self.ortho_link(
                t("dxf.review.link_jpg4096"), "jpg4096", level, "ortho-link-jpg4096"
            )
            self.ortho_link(t("dxf.review.link_png"), "png", level, "ortho-link-png")
            ui.button(
                t("dxf.review.open_folder"),
                icon="folder_open",
                on_click=lambda: self.open_ortho_folder(level),
            ).props("flat no-caps").mark("ortho-folder").set_enabled(has_ortho)
        last = controller.last_export()
        if last:
            with ui.column().classes("gap-0"):
                coordinates = str(last.get("coordinates", "local"))
                ui.label(
                    t(
                        "dxf.review.last_export",
                        coordinates=translate_or(
                            f"dxf.review.coordinate_value.{coordinates}", coordinates
                        ),
                        audit=last.get("audit", t("dxf.review.audit_unknown")),
                        detail=last.get("audit_detail", ""),
                    )
                ).classes("text-sm").mark("last-export")
                for path in last.get("files", []):
                    ui.label(str(path)).classes("sam-muted text-xs")
        self.apply_busy(controller.is_running())

    def set_segment_source(self, source: str | None) -> None:
        if not source:
            return
        try:
            self.controller.set_segment_source(source)
        except ValueError as error:
            ui.notify(str(error), type="negative")
            return
        self.review_section.refresh()

    def set_plan_variant(self, variant: str | None) -> None:
        if not variant:
            return
        self.controller.set_plan_variant(variant)
        result = self.controller.plan_result(self.review_level, variant)
        if self.review_canvas is None or result is None:
            self.review_section.refresh()
            return
        view = self.controller.state.view
        compare = bool(view.get("compare_plans", False))
        primary_variant = "pointcloud" if compare else variant
        primary = self.controller.plan_result(self.review_level, primary_variant)
        if primary is None:
            self.review_section.refresh()
            return
        ortho = self.controller.ortho_result(self.review_level)
        use_ortho = (
            self.controller.background_source == "ortho" or compare
        ) and ortho is not None
        image_source = str(view.get("image_source", "rgb"))
        image = (
            ortho_preview_url(self.controller, self.review_level)
            if use_ortho
            else background_url(self.controller, self.review_level, image_source)
        )
        bounds = ortho.grid.bounds if use_ortho else primary.background.bounds
        clean = (
            self.controller.plan_result(self.review_level, "ortho") if compare else None
        )
        self.review_canvas.show(
            payload_url(self.controller, self.review_level, primary_variant),
            image,
            bounds,
            payload_url(self.controller, self.review_level, "ortho")
            if clean is not None and compare
            else None,
        )
        self.review_status.refresh()

    def set_compare_mode(self, enabled: bool) -> None:
        self.controller.set_view_option("compare_plans", enabled)
        self.set_plan_variant(self.controller.state.plan_variant)

    def ortho_link(self, label: str, kind: str, level: str | None, marker: str) -> None:
        """Add an orthophoto download link, disabled until its cached artifact exists."""
        path = self.controller.ortho_file(level, kind)
        if path is None:
            ui.label(label).classes("sam-muted text-sm").mark(marker)
            return
        from samcloud.app.dxf_review_canvas import ORTHO_ROUTE, level_key

        href = f"{ORTHO_ROUTE}/{level_key(level)}/{kind}?v={self.controller.ortho_version(level)}"
        ui.link(label, target=href, new_tab=True).classes("text-sm").mark(marker)

    def set_background_source(self, source: str) -> None:
        self.controller.set_background_source(source)
        if self.review_canvas is not None:
            level = self.review_level
            variant = self.controller.state.plan_variant
            compare = bool(self.controller.state.view.get("compare_plans", False))
            primary_variant = "pointcloud" if compare else variant
            primary = self.controller.plan_result(level, primary_variant)
            ortho = self.controller.ortho_result(level)
            if primary is not None:
                image = (
                    ortho_preview_url(self.controller, level)
                    if source == "ortho" and ortho is not None
                    else background_url(
                        self.controller,
                        level,
                        str(self.controller.state.view.get("image_source", "rgb")),
                    )
                )
                bounds = (
                    ortho.grid.bounds
                    if source == "ortho" and ortho is not None
                    else primary.background.bounds
                )
                clean = self.controller.plan_result(level, "ortho") if compare else None
                self.review_canvas.show(
                    payload_url(self.controller, level, primary_variant),
                    image,
                    bounds,
                    payload_url(self.controller, level, "ortho")
                    if clean is not None and compare
                    else None,
                )
        self.review_status.refresh()

    def open_ortho_folder(self, level: str | None) -> None:
        """Open the existing orthophoto cache folder in Windows Explorer."""
        folder = self.controller.ortho_dir(level)
        if not folder.is_dir():
            ui.notify(t("dxf.review.no_ortho_folder"), type="warning")
            return
        try:
            os.startfile(str(folder))
        except OSError as error:
            ui.notify(
                t("dxf.review.open_ortho_folder_failed", error=error), type="negative"
            )

    async def save_snapshot(
        self, variant: str = "pointcloud", level_id: str | None = None
    ) -> None:
        view = self.controller.state.view
        target = self.review_level if level_id is None else level_id
        try:
            path = await run.io_bound(
                self.controller.save_snapshot,
                target,
                str(view.get("image_source", "rgb")),
                float(view.get("image_opacity", 1.0)),
                float(view.get("dxf_opacity", 1.0)),
                sorted(self.hidden_layers),
                variant,
                variant == "ortho"
                and str(view.get("result_background", "ortho")) == "ortho",
            )
        except (ValueError, RuntimeError) as error:
            ui.notify(str(error), type="negative")
            return
        ui.notify(t("dxf.review.snapshot_saved", path=path))

    def build_review_settings(self) -> None:
        controller = self.controller
        view = controller.state.view
        with ui.expansion(t("dxf.settings.title"), icon="tune").classes("w-full"):
            with ui.row().classes("items-end gap-4"):
                ui.number(
                    t("dxf.settings.cell_size"),
                    value=controller.state.overrides.get("cell_size"),
                    min=0.001,
                    format="%.3f",
                    on_change=lambda event: self.change_setting(
                        controller.set_cell_size, event.value if event.value else None
                    ),
                ).classes("w-56").props("outlined dense clearable").mark("cell-size")
                if controller.mode == "indoor":
                    ui.toggle(
                        {
                            "centerlines": t("dxf.settings.wall_centerlines"),
                            "polygons": t("dxf.settings.wall_polygons"),
                        },
                        value="centerlines"
                        if view.get("wall_centerlines", True)
                        else "polygons",
                        on_change=lambda event: self.change_setting(
                            controller.set_view_option,
                            "wall_centerlines",
                            event.value == "centerlines",
                        ),
                    ).mark("wall-output")
                    ui.switch(
                        t("dxf.settings.door_swing"),
                        value=bool(view.get("door_swing_arc", False)),
                        on_change=lambda event: self.change_setting(
                            controller.set_view_option,
                            "door_swing_arc",
                            bool(event.value),
                        ),
                    ).mark("door-swing")
            ui.label(t("dxf.view.orthophoto")).classes("text-sm q-mt-md")
            with ui.row().classes("items-end gap-4"):
                ortho = controller.state.ortho
                ui.number(
                    t("dxf.settings.pixel_outdoor"),
                    value=ortho.get("pixel_size_outdoor"),
                    min=0.001,
                    format="%.3f",
                    on_change=lambda event: self.change_setting(
                        controller.set_ortho_option,
                        "pixel_size_outdoor",
                        event.value if event.value else None,
                    ),
                ).classes("w-56").props("outlined dense clearable").mark(
                    "ortho-pixel-outdoor"
                )
                ui.number(
                    t("dxf.settings.pixel_indoor"),
                    value=ortho.get("pixel_size_indoor"),
                    min=0.001,
                    format="%.3f",
                    on_change=lambda event: self.change_setting(
                        controller.set_ortho_option,
                        "pixel_size_indoor",
                        event.value if event.value else None,
                    ),
                ).classes("w-56").props("outlined dense clearable").mark(
                    "ortho-pixel-indoor"
                )
                ui.number(
                    t("dxf.settings.max_side"),
                    value=ortho.get("max_side"),
                    min=1000,
                    max=30000,
                    step=1,
                    on_change=lambda event: self.change_setting(
                        controller.set_ortho_option,
                        "max_side",
                        event.value if event.value else None,
                    ),
                ).classes("w-56").props("outlined dense clearable").mark(
                    "ortho-max-side"
                )
                ui.number(
                    t("dxf.settings.cut_below_ceiling"),
                    value=ortho.get("cut_below_ceiling"),
                    min=0.0,
                    max=1.0,
                    format="%.3f",
                    on_change=lambda event: self.change_setting(
                        controller.set_ortho_option,
                        "cut_below_ceiling",
                        event.value if event.value else None,
                    ),
                ).classes("w-56").props("outlined dense clearable").mark("ortho-cut")
            for row in controller.layer_settings():
                name = row["name"]
                band = row["z_band"] or [None, None]
                with ui.row().classes("items-center gap-3 no-wrap"):
                    ui.label(name).classes("w-24 text-sm")
                    ui.select(
                        list(LAYER_MODES),
                        value=row["mode"] if row["mode"] in LAYER_MODES else None,
                        on_change=lambda event, layer=name: self.change_setting(
                            controller.set_layer_mode, layer, event.value
                        )
                        if event.value
                        else None,
                    ).classes("w-40").props("outlined dense").mark(f"layer-mode-{name}")
                    low = (
                        ui.number(t("dxf.settings.z_min"), value=band[0], format="%.2f")
                        .classes("w-24")
                        .props("outlined dense")
                        .mark(f"layer-zmin-{name}")
                    )
                    high = (
                        ui.number(t("dxf.settings.z_max"), value=band[1], format="%.2f")
                        .classes("w-24")
                        .props("outlined dense")
                        .mark(f"layer-zmax-{name}")
                    )
                    low.on_value_change(
                        lambda _event, layer=name, a=low, b=high: self.change_band(
                            layer, a.value, b.value
                        )
                    )
                    high.on_value_change(
                        lambda _event, layer=name, a=low, b=high: self.change_band(
                            layer, a.value, b.value
                        )
                    )
                    if row["overridden"]:
                        ui.label(t("dxf.settings.project_override")).classes(
                            "sam-muted text-xs"
                        )

    def change_band(self, layer: str, low: float | None, high: float | None) -> None:
        if low is None or high is None:
            return
        self.change_setting(self.controller.set_layer_z_band, layer, low, high)

    def change_setting(self, action: Callable[..., Any], *args: Any) -> None:
        try:
            action(*args)
        except ValueError as error:
            ui.notify(str(error), type="negative")
            return
        self.settings_changed()


def _layer_rgb(result: Any, name: str) -> tuple[int, int, int]:
    from samcloud.dxf.result import aci_to_rgb

    return aci_to_rgb(int(result.layer_colors.get(name, 7)))
