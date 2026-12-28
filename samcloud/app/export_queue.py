# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Export queue of the DXF/IFC views: one state per project, worked off for the whole app.

An accepted edit or a manual step needs two exports (DXF, then IFC).  ``advance`` does one step of a project: it notices
that a run ended, records the result and starts the next queued export.  ``create_application`` calls ``tick`` every
second, so both exports finish on any page (or on none); an open page calls ``advance`` as well.  Everything runs on
the event loop without awaiting in between, so a step is never started twice.  Pages compare ``PageState.runs`` (finished
runs) with the number they last showed and reload when it changed - also when a run ended between two of their polls.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from samcloud.app.i18n import t, translate_or
from samcloud.assistant import limit_wait
from samcloud.drone import env_job

LOGGER = logging.getLogger(__name__)

ACTION_LABELS: dict[str, str] = {
    "preview": "dxf.action.preview",
    "align": "dxf.action.align",
    "levels": "dxf.action.levels",
    "generate": "dxf.action.generate",
    "export": "dxf.action.export",
    "ortho": "dxf.action.ortho",
    "segment": "dxf.action.segment",
    "clean_plan": "dxf.action.clean_plan",
    "prepare_levels": "dxf.action.prepare_levels",
    "run_all": "dxf.action.run_all",
    "export_ifc": "dxf.action.export_ifc",
    "refine_openings": "dxf.action.refine_openings",
}
"""Job action -> translation key of its display label (resolved at render time by action_label)."""

ENV_ACTION_PREFIX = "env:"
"""Assistant export action of the environment chain: ``env:<steps>[:cad_only]`` (see ``OutdoorDomain.export_actions``)."""

VIEW_PLAN, VIEW_IFC = "plan", "ifc"
EXPORT_VIEWS: dict[str, tuple[str, ...]] = {
    "export": (VIEW_PLAN,),
    "export_ifc": (VIEW_IFC,),
    "run_all": (VIEW_PLAN, VIEW_IFC),
}
"""Job action -> views whose files it writes (environment runs always write both)."""

GPU_ACTIONS = frozenset({"ortho", "segment", "clean_plan", "run_all"})
"""Job actions that need the graphics card: they wait for a running Gaussian splat (see ``needs_gpu``)."""

Step = tuple[str, str | None]  # (job action, storey id; None = the site, or every storey indoors)


def parse_env_action(action: str) -> tuple[str, bool] | None:
    """``"env:scene,export,qa:cad_only"`` -> ``("scene,export,qa", True)``; None for other actions."""
    if not str(action).startswith(ENV_ACTION_PREFIX):
        return None
    parts = str(action)[len(ENV_ACTION_PREFIX) :].split(":")
    steps = parts[0].strip()
    return steps, "cad_only" in [part.strip() for part in parts[1:]]


def action_label(action: str, fallback: str | None = None) -> str:
    """Translated display label of a DXF job action; unknown actions show ``fallback`` (default: the action itself)."""
    if str(action).startswith(ENV_ACTION_PREFIX):
        return t("assistant.panel.update_env_action")
    key = ACTION_LABELS.get(action)
    if key is None:
        return action if fallback is None else fallback
    return t(key)


def job_state_label(job_state: str) -> str:
    """Translated job state (done, failed, cancelled, ...); unknown states are shown as-is."""
    return translate_or(f"dxf.job_state.{job_state}", job_state)


def environment_failure(status: dict[str, Any]) -> str:
    """Failed step and reason of an environment run ('' when unknown)."""
    failed = next(
        (
            item
            for item in status.get("steps") or []
            if item.get("status") == "failed"
        ),
        None,
    )
    if failed is None:
        return str(status.get("error") or "")
    return t(
        "assistant.panel.update_env_failed_step",
        step=t(f"dxf.compute.env_steps.{failed['name']}"),
        error=str(
            failed.get("error") or status.get("error") or job_state_label("failed")
        ),
    )


def no_outcome() -> dict[str, Any]:
    return {"state": None, "error": None, "plan_stale": False, "warning": ""}


@dataclass
class PageState:
    """What the views of a project share across page visits (kept while the app runs)."""

    controller: Any = None  # DxfPageController of the page opened last; the queue starts its jobs with it
    level: str | None = None  # storey selected in the compute card
    ifc_choice: str | None = None  # source of the IFC viewer (building / storey)
    queue: list[Step] = field(default_factory=list)  # export steps still to run
    job: str | None = None  # export step started from the queue and still running
    forced: Step | None = None  # the waiting step that recomputes everything, also what is up to date
    manual: str | None = None  # manual step the queue waits for; the queue is dropped when it fails
    step: Step | None = None  # the running job when the app started it itself
    limit_run: str = ""  # all jobs of one request of the user are one run for the waits for the AI usage limit
    running: bool = False  # a job was running at the last look
    stopping: bool = False  # the dashboard is stopping this project and its follow-up jobs
    tick_error: str = ""  # last error of ``tick``, logged once
    runs: int = 0  # finished runs; every page compares it with the number it last showed
    last: dict[str, Any] = field(default_factory=dict)  # the run that ended last: {"action", "state", "ours", "warning"}
    # result of the last automatic update: {"state": None | "done" | "failed", "error", "plan_stale", "warning"}
    outcome: dict[str, Any] = field(default_factory=no_outcome)
    failed: dict[tuple[str, str | None], str] = field(default_factory=dict)  # (view, storey) -> why its last export failed


_PAGE_STATES: dict[Path, PageState] = {}


def page_state_for(project_directory: Path | str) -> PageState:
    return _PAGE_STATES.setdefault(Path(project_directory).resolve(), PageState())


def views_of(action: str, controller: Any) -> tuple[str, ...]:
    """The views whose files a job action writes; outdoor projects without the environment chain have no IFC export."""
    if str(action).startswith(ENV_ACTION_PREFIX):
        return (VIEW_PLAN, VIEW_IFC)
    views = EXPORT_VIEWS.get(str(action), ())
    if controller.mode != "indoor" and not controller.uses_environment_chain:
        return tuple(view for view in views if view != VIEW_IFC)
    return views


def storeys_of(level: str | None, controller: Any) -> list[str | None]:
    """The storeys a step works on: ``level``, or every storey for None indoors ([None] = the outdoor site)."""
    if level is not None or controller.mode != "indoor":
        return [level]
    return [str(item["id"]) for item in controller.available_levels()] or [None]


def is_running(controller: Any) -> bool:
    return controller.environment_running() if controller.uses_environment_chain else controller.is_running()


def any_running() -> bool:
    """Whether a DXF/IFC or environment job of any project opened since the app started is running."""
    return any(is_running(state.controller) for state in list(_PAGE_STATES.values()) if state.controller is not None)


def needs_gpu(action: str) -> bool:
    environment = parse_env_action(action)
    return action in GPU_ACTIONS if environment is None else not environment[1]


def _next_step(state: PageState) -> Step:
    action, level = state.queue[0]
    if action == "export" and not state.controller.assistant_export_ready(level):
        return "run_all", level  # the cache vanished while waiting: compute everything
    return action, level


def waits_for_splat(state: PageState) -> bool:
    """Whether the next queued step needs the graphics card while a Gaussian splat is being computed on it."""
    from samcloud.app import splat_jobs  # it imports this module

    return bool(state.queue) and needs_gpu(_next_step(state)[0]) and splat_jobs.running_project() is not None


def gpu_step_waiting() -> bool:
    """Whether a queued step takes the graphics card next: the following splat lets it pass, so neither waits for ever."""
    return any(
        state.queue and not state.tick_error and needs_gpu(_next_step(state)[0])
        for state in list(_PAGE_STATES.values())
        if state.controller is not None
    )


def running_step(state: PageState) -> Step:
    """The running job; its storey is unknown (None) when another page or process started it."""
    if state.step is not None:
        return state.step
    if state.controller.uses_environment_chain:
        return ENV_ACTION_PREFIX, None
    return str(state.controller.job_status().get("action", "")), None


def record_exports(state: PageState, steps: list[Step], error: str | None) -> None:
    """Remember per view and storey whether its last export worked (``error`` None) or why it failed."""
    for action, level in steps:
        for view in views_of(action, state.controller):
            for storey in storeys_of(level, state.controller):
                if error is None:
                    state.failed.pop((view, storey), None)
                else:
                    state.failed[(view, storey)] = error


@contextmanager
def one_run(state: PageState, *, new: bool = False) -> Iterator[None]:
    """Start a job inside: it belongs to the run of the queue, so "wait at most three times" and "do not wait" hold for all
    its storeys.  ``new``: the user asked for something new."""
    if new or not state.limit_run:
        state.limit_run = limit_wait.new_run()
    with limit_wait.one_run(state.limit_run):
        yield


def job_started(state: PageState, action: str, level: str | None = None) -> None:
    """A page started this job itself."""
    state.step, state.running = (action, level), True


def advance(state: PageState) -> None:
    """One look at the project: record a run that ended and start the next queued export."""
    if state.controller is None or state.stopping:
        return
    if is_running(state.controller):
        state.running = True
        return
    if state.running or state.job is not None or state.manual is not None:
        _finish_run(state)
    if state.queue:
        start_next(state)


def tick() -> None:
    """Every second for the whole app: projects with a running job or waiting exports."""
    for state in list(_PAGE_STATES.values()):
        if state.running or state.queue or state.job is not None or state.manual is not None:
            try:
                advance(state)
                state.tick_error = ""
            except Exception as error:  # noqa: BLE001 - one broken project never stops the queue of the others
                if repr(error) != state.tick_error:  # every second the same one: log it once
                    LOGGER.exception("export queue: could not advance")
                state.tick_error = repr(error)


def _finish_run(state: PageState) -> None:
    controller = state.controller
    try:
        controller.refresh_state()
    except Exception:  # noqa: BLE001 - unreadable state file: the run still ends and the queue goes on with the old state
        LOGGER.exception("export queue: project state not reloaded")
    step = running_step(state)
    ours, manual = state.job, state.manual
    state.step = state.job = state.manual = None
    state.running = False
    if controller.uses_environment_chain:
        status = controller.environment_status()
        job_state = "done" if status["state"] == "finished" else "failed"
        detail = "" if job_state == "done" else environment_failure(status)
    else:
        status = controller.job_status()
        job_state = str(status.get("state", ""))
        detail = str(status.get("message") or "").strip()
    error = None
    if job_state != "done":
        error = t(
            "assistant.panel.update_failed",
            action=action_label(step[0], t("dxf.job.fallback")),
            error=detail or job_state_label(job_state or "failed"),
        )
    steps = [step]
    if error is not None and (ours is not None or manual is not None):
        steps += state.queue  # dropped with the failed step
        state.queue, state.forced = [], None
    record_exports(state, steps, error)
    if ours is not None:
        if error is not None:
            state.outcome = {"state": "failed", "plan_stale": False, "error": error}
        else:
            if detail and detail not in state.outcome.get("warning", ""):  # done, but not everything was carried over
                state.outcome["warning"] = "\n".join(filter(None, (state.outcome.get("warning"), detail)))
            if ours == "export":
                state.outcome["plan_stale"] = bool((controller.last_export() or {}).get("plan_stale"))
            if not state.queue:
                state.outcome["state"] = "done"
    if not state.queue:
        state.limit_run = ""
    if step[0] == "run_all" and job_state == "done":
        controller.set_plan_variant("ortho")
    state.last = {"action": step[0], "state": job_state, "ours": ours is not None, "warning": detail if job_state == "done" else ""}
    state.runs += 1


def start_next(state: PageState) -> bool:
    """Start the next queued export; False when nothing waits, the start failed (``outcome`` has the reason) or the step
    stays in the queue until a Gaussian splat is finished (``waits_for_splat``)."""
    if state.stopping or not state.queue or waits_for_splat(state):
        return False
    controller = state.controller
    action, level = _next_step(state)
    queued = state.queue.pop(0)
    if action != queued[0]:
        state.queue = []  # the full computation writes the other exports too
    force, state.forced = state.forced == queued, None
    environment = parse_env_action(action)
    try:
        if environment is not None:
            if controller.blocked_message is not None:
                raise ValueError(controller.blocked_message)
            from samcloud.app import splat_jobs  # it imports this module

            splat_jobs.require_no_run(controller.project_dir)
            with one_run(state):
                env_job.start_environment_job(controller.project_dir, force, steps=environment[0] or None, cad_only=environment[1])
        elif action == "export":
            # the panel only exists in the ortho view: the assistant export always writes the ortho plan and
            # exports a stale cached plan as it is (``--assistant``)
            with one_run(state):
                controller.start_job(action, level, assistant=True)
        else:
            with one_run(state):
                controller.start_job(action, level, **({"force": True} if force else {}))
    except (ValueError, RuntimeError, OSError) as error:
        reason = t("dxf_ui.errors.environment_running") if environment is not None and isinstance(error, RuntimeError) else error
        message = t("assistant.panel.export_start_failed", error=reason)
        record_exports(state, [(action, level), *state.queue], message)
        state.queue, state.job = [], None
        state.outcome = {"state": "failed", "error": message, "plan_stale": False}
        return False
    state.job = action
    job_started(state, action, level)
    return True
