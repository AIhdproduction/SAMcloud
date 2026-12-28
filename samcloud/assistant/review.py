# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Automatic AI review while DXF / IFC are generated: a systematic pass over ALL elements of a level / site.

:func:`run_review` (called by the DXF / IFC jobs after the plan / scene is built and before the export) goes through every
element of the scope in small, related batches (walls, openings, furniture, ceiling objects, rooms; outdoors buildings,
fences, site walls, curbs, trees, manholes, pavement), each checked exactly once:

* geometry accuracy against the point cloud (the ``element_fit`` metrics are pre-computed into the batch prompt) and
* the TYPE / class (wall vs wardrobe vs shelf vs table ...), with photo evidence (``element_photos``) for doubtful ones
  when the model sees images,

then one open final turn over the whole storey / site.  The agent context is one of two separate, self-contained
ones, chosen by ``kind``: indoor (:mod:`samcloud.assistant.prompts_indoor`) or outdoor
(:mod:`samcloud.assistant.prompts_outdoor`), on top of a small shared core (:mod:`samcloud.assistant.prompts_review`);
batch size and photos per batch follow the model's context window (:func:`review_budget`), every edit needs a reason
and a batch the QA rejects is salvaged edit by edit (:func:`samcloud.assistant.agent._salvage`).  The model works with the domain's tools on tier ``"full"``
(:func:`samcloud.assistant.agent.run_turn`); every proposal passes the domain QA and is stored through
:meth:`samcloud.assistant.history.History.accept_with_report` with ``source="ai_review"``: it lands in ``edits.json``,
is undoable in the UI and is re-applied after recomputes.  The total time limit grows with the project: it is computed
from the objects and failing checks, capped at eight hours (24 for very large projects, :func:`time_limit`), and logged before
the start; ``review_timeout_s`` > 0 is an optional hard override.  When it is hit, the remaining objects count as
unchecked, the edits made so far stay and the status is ``ok`` with a reason.  Hang protection: the provider's
per-request timeout and a stall guard (``review_stall_s``, default 600 s without any answer / tool call -> the hung
provider / process is cancelled, the batch is retried once at half size and half objects that stall again stay
unchecked, the review goes on); every stall is logged with its phase / tool / args and counted in the report; a loop
guard caps the turns at ``max(ceil(elements / batch), batches) * 2 + 2``.  SAMcloud's own QA after an answer (outdoor:
IFC + DXF build and CAD checks, minutes on a large drone site) is progress, not a hang: the heartbeat is kept alive while
it runs (``review_qa_stall_s``, default 1800 s; a longer QA stalls in phase ``qa``), and the Claude subscription's
session timeout does not count it.
``review_token_budget`` (optional, off by default) stops at a token total.

Visual flow (P1e, switch ``review_visual_flow``, default on; :mod:`samcloud.assistant.review_visual`): when the project
has measurable photos the photo realism of the model is measured ONCE per review (cached state, privacy masks ensured
before any photo is shown); a visual pass shows the model drawn into about every 10th photo (contact sheets, worst
elements first) and the overview pictures, and the model writes a structured todo list that seeds the batch order and is
shown in the later batches; the batch rows / dossiers carry the realism scores, the signed corrections with consensus
and overlay photos; after every stored batch the score guard's check loop measures the changed elements again and takes
back an edit that lowered their realism; the final turn gets the hotspots that remain.  Without photos (or with the
switch off) the review runs exactly as before.  Provider profiles (:mod:`samcloud.assistant.review_profiles`) set the
image budget, image size, effort and answer room per provider.

It never raises for provider / model / tool problems: the report says ``failed`` / ``skipped`` with a reason and the CAD
export continues exactly as without the AI.  Each run is appended to ``<project>/reports/ai_review_<scope>.json``.

:func:`setup_hint` tells what to do when the configured AI is not usable (Ollama missing / not running / model not
pulled, claude CLI missing, API key missing); :func:`review_settings_active` uses it.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import logging
import math
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from samcloud.assistant import focus as project_focus
from samcloud.assistant.photo_phase import photo_phase_enabled
from samcloud.assistant.tool_budget import BONUS_CALLS, base_name, merge_budget

LOGGER = logging.getLogger(__name__)

REPORT_SOURCE = "ai_review"
REPORT_KEEP = 50  # runs kept per report file
THREAD_GRACE_S = 20.0
CANCEL_WAIT_S = 10.0  # a stalled worker thread gets this long to end after the provider was cancelled
MIN_TURN_S = 20.0  # with an optional total time limit: a batch is only started with at least this much time left
STALL_S = 600.0  # default stall guard: no answer / tool call for this long -> cancel, retry once at half size
POLL_S = 0.5
ALIVE_FORWARD_S = 60.0  # forward inner liveness (heartbeat advanced) to the outer hang guard at most this often
# SAMcloud's own QA after an answer (outdoor: IFC + DXF build and CAD checks, minutes on a large drone site) is progress,
# not a hung model: the heartbeat is kept alive while it runs, for at most this long (``review_qa_stall_s``)
QA_KEEPALIVE_S = 1800.0
KEEPALIVE_TICK_S = 5.0
CONNECTION_RETRY_DELAYS_S = (5.0, 15.0, 30.0)
AGENT_SESSION_FACTOR = 4  # an agentic session (Claude subscription) may run this many stall periods at most
MIN_REVIEW_TIMEOUT_S = 30.0
MAX_TOOL_CALLS_PER_BATCH = 24
FINAL_TURN_SHARE = 0.15  # with a hard review_timeout_s override: time share kept for the open final turn
COMPACT_SUMMARY_CHARS = 2500  # P4: the compact review summary of the final session with a small context window
DEFAULT_SECONDS_PER_OBJECT = 180.0
FINAL_TURN_S = 1800.0
OLLAMA_KV_MARGIN_GB = 3.5  # legacy margin (KV cache at 32k + runtime); gpu_plan now uses providers.ollama.vram_need_gb
FATAL_KINDS = (
    "auth",
    "unreachable",
    "model_missing",
    "no_tools",
    "not_configured",
    "no_model",
    "cost_limit",
    "rate_limited",
)
TYPE_ORDER_INDOOR = (
    "wall",
    "door",
    "window",
    "passage",
    "opening",
    "furniture",
    "ceiling_object",
    "column",
    "stair",
    "room",
)
TYPE_ORDER_OUTDOOR = (
    "building",
    "site_wall",
    "fence",
    "curb",
    "tree",
    "manhole",
    "pavement",
)
TYPE_OPS = (
    "set_furniture_class",
    "convert_wall_to_furniture",
    "set_pavement_kind",
    "convert_fence_to_site_wall",
    "convert_site_wall_to_fence",
    "convert_tree_to_shrub",
)
# context budget of a review turn (tokens): what the system prompt + tool definitions + batch text need before photos,
# and what one photo crop costs; from them the photos per batch and the batch size follow (see review_budget)
BASE_CONTEXT_TOKENS = 14000
PHOTO_TOKENS = 1600
MIN_PHOTOS_PER_BATCH = 2
MAX_PHOTOS_PER_BATCH = 40
TOOL_CALLS_BASE = 12
TOOL_CALLS_PER_OBJECT = 8
MAX_TOOL_CALLS = 120
FINAL_TOOL_CALLS = 80
MAX_DOUBTFUL_LISTED = 40
LARGE_CONTEXT_TOKENS = 60000  # from here on a batch may hold more objects
SMALL_CONTEXT_TOKENS = 24576  # below (a 16k local model): at most 2 objects per batch
MIDDLE_CONTEXT_TOKENS = 49152  # below (a 32k local model): at most 4 objects per batch
PROMPT_TOKENS_PER_OBJECT = 330  # batch question per object (measured on a real storey: at most ~930 characters)
PROMPT_TOKENS_BATCH = (
    400  # batch question without its objects (rooms, score hint, rules of the turn)
)
MIN_LOOP_ROOM_TOKENS = 2000  # the tool loop of a batch keeps at least this room, else fewer objects per batch
PHOTO_ROOM_SHARE = 0.5  # share of the tool-loop room the photos of one batch may take
MIN_TOOL_ROOM_TOKENS = 800  # besides one photo, the tool loop of a one-object batch needs at least this much room
FINAL_SPLIT_BELOW = (
    120000  # a context window below this gets the final turn in parts (one per topic)
)
# the parts of the final turn of a small window: (name, object types, focus of the part)
FINAL_PARTS: dict[str, tuple[tuple[str, tuple[str, ...], str], ...]] = {
    "indoor": (
        (
            "rooms",
            ("room", "ceiling", "floor", "slab", "ceiling_object"),
            "rooms, floors and ceilings: every room has a floor and a ceiling, a closed outline and a correct name in "
            "German and English",
        ),
        (
            "walls",
            ("wall", "door", "window", "passage", "opening", "column", "stair"),
            "walls and openings: walls closed, straight, the right thickness, no spikes; doors, windows and passages "
            "where the photos show them",
        ),
        (
            "furniture",
            ("furniture",),
            "furniture and labels: every piece placed and classified correctly, everything "
            "labelled",
        ),
    ),
    "outdoor": (
        (
            "buildings",
            ("building",),
            "buildings and roofs: straight roof edges, ridges and steps, right heights, labelled",
        ),
        (
            "site",
            ("site_wall", "fence", "curb", "pavement", "marking"),
            "site walls, fences, curbs and pavement: closed surfaces (the road continues under vehicles), correct kinds, "
            "labelled",
        ),
        (
            "objects",
            ("tree", "manhole"),
            "trees, manholes and everything else: no phantoms, no duplicates, labelled",
        ),
    ),
}
OLLAMA_SIZES_GB = {
    "smtek/Qwen3.8-27B:Q3_K_XL": 14,
    "qwen3.5:27b": 17,
    "gemma4:26b": 18,
    "ministral-3:14b": 9,
    "gemma4:e4b": 10,
}

_TEXTS: dict[str, dict[str, str]] = {
    "disabled": {"de": "KI ist ausgeschaltet.", "en": "The AI is switched off."},
    "auto_off": {
        "de": "Automatische KI-Prüfung ist ausgeschaltet.",
        "en": "The automatic AI review is switched off.",
    },
    "env_off": {
        "de": "Automatische KI-Prüfung per SAMCLOUD_AI_REVIEW ausgeschaltet.",
        "en": "Automatic AI review switched off by SAMCLOUD_AI_REVIEW.",
    },
    "tests": {
        "de": "Automatische KI-Prüfung in Tests ausgeschaltet.",
        "en": "Automatic AI review is off in tests.",
    },
    "ollama_missing": {
        "de": "Ollama ist nicht installiert: https://ollama.com/download installieren und starten, dann "
        "`ollama pull {model}` ausführen.",
        "en": "Ollama is not installed: install it from https://ollama.com/download, start it, then run "
        "`ollama pull {model}`.",
    },
    "ollama_down": {
        "de": "Ollama läuft nicht: Ollama starten (Startmenü oder `ollama serve`).",
        "en": "Ollama is not running: start Ollama (start menu or `ollama serve`).",
    },
    "model_missing": {
        "de": "Modell {model} fehlt: im Terminal `ollama pull {model}` ausführen{size}.",
        "en": "Model {model} is missing: run `ollama pull {model}` in a terminal{size}.",
    },
    "no_model": {
        "de": "Kein KI-Modell gewählt: in den Einstellungen ein Modell auswählen.",
        "en": "No AI model selected: choose a model in the settings.",
    },
    "claude_sdk": {
        "de": "claude-agent-sdk fehlt: `pip install claude-agent-sdk` im SAMcloud-venv ausführen.",
        "en": "claude-agent-sdk is missing: run `pip install claude-agent-sdk` in the SAMcloud venv.",
    },
    "claude_cli": {
        "de": "Claude Code installieren: `npm install -g @anthropic-ai/claude-code`, dann `claude setup-token` "
        "(Token in den Einstellungen eintragen) oder `claude` einmal starten und anmelden.",
        "en": "Install Claude Code: `npm install -g @anthropic-ai/claude-code`, then `claude setup-token` "
        "(enter the token in the settings) or start `claude` once and log in.",
    },
    "cloud_consent": {
        "de": "{provider} schickt Bilder und Plandaten an einen Cloud-Dienst: bitte in den KI-Einstellungen einmal speichern "
        "und zustimmen, oder dort einen lokalen Anbieter wählen.",
        "en": "{provider} sends pictures and plan data to a cloud service: please save the AI settings once and agree, or "
        "choose a local provider there.",
    },
    "api_key": {
        "de": "API-Key in den Einstellungen eintragen ({provider}).",
        "en": "Enter the API key in the settings ({provider}).",
    },
    "no_domain": {
        "de": "Für diese Ebene gibt es kein Plan- / Szenenmodell.",
        "en": "This level has no plan / scene model.",
    },
    "no_full": {
        "de": "Diese Projektart unterstützt die automatische Prüfung nicht.",
        "en": "This project type does not support the automatic review.",
    },
    "timeout": {
        "de": "Zeitlimit erreicht ({seconds} s).",
        "en": "Time limit reached ({seconds} s).",
    },
    "token_budget": {
        "de": "Token-Budget erreicht ({tokens}).",
        "en": "Token budget reached ({tokens}).",
    },
    "limit": {
        "de": "KI-Prüfung: {count} Objekte × {per:.0f} s + {final:.0f} s = max. {text}",
        "en": "AI review: {count} objects × {per:.0f} s + {final:.0f} s = max. {text}",
    },
    "limit_override": {
        "de": "KI-Prüfung: festes Zeitlimit {text}",
        "en": "AI review: fixed time limit {text}",
    },
    "limit_hit": {
        "de": "Zeitlimit erreicht ({text}): {count} Objekte ungeprüft, bisherige Änderungen bleiben.",
        "en": "Time limit reached ({text}): {count} objects unchecked, the changes so far are kept.",
    },
    "points_only": {
        "de": "Modell {model} ohne Bildverständnis – Fotos werden übersprungen, die KI prüft nur mit Geometrie "
        "und Punktwolke. Für Fotos in den Einstellungen ein Vision-Modell wählen (Hinweis „Bilder: ja“).",
        "en": "Model {model} has no image understanding – photos are skipped, the AI checks with geometry and "
        'the point cloud only. For photos choose a vision model in the settings (note "images: yes").',
    },
    "no_cloud": {
        "de": "Punktwolke nicht lesbar: Änderungen, die etwas entfernen, werden abgelehnt.",
        "en": "Point cloud not readable: changes that remove something are refused.",
    },
    "photos_off": {
        "de": "Fotos für die KI-Prüfung ausgeschaltet: nur Punktwolke.",
        "en": "Photos are switched off for the AI review: point cloud only.",
    },
    "turn_cap": {
        "de": "Maximale Anzahl Durchgänge erreicht ({turns}).",
        "en": "Maximum number of turns reached ({turns}).",
    },
    "unexpected": {
        "de": "Unerwarteter Fehler in der KI-Prüfung ({detail}).",
        "en": "Unexpected error in the AI review ({detail}).",
    },
    "gpu_full": {
        "de": "GPU zu voll für {model}: {free:.1f} GB frei, nötig {need:.1f} GB schon mit dem kleinsten Kontext "
        "({floor} Tokens). Die KI-Prüfung läuft nicht (kein Wechsel auf ein anderes Modell). Andere "
        "GPU-Programme schliessen und neu starten.",
        "en": "GPU too full for {model}: {free:.1f} GB free, {need:.1f} GB needed even with the smallest context "
        "({floor} tokens). The AI review does not run (no switch to another model). Close other GPU "
        "programs and start again.",
    },
    "window_small": {
        "de": "Kontextfenster von {model} zu klein ({window} Tokens): Regeln + Ziel ~{system}, Werkzeuge "
        "~{tools}, ein Objekt ~{prompt} Tokens lassen nur ~{room} Tokens für Werkzeug-Ergebnisse und "
        "ein Foto (nötig ~{need}). Mindestens {minimum} Tokens Kontext nötig (ollama_num_ctx_min "
        "erhöhen oder GPU-Speicher freigeben).",
        "en": "Context window of {model} too small ({window} tokens): rules + goal ~{system}, tools ~{tools}, "
        "one object ~{prompt} tokens leave only ~{room} tokens for tool results and one photo (needed "
        "~{need}). At least {minimum} tokens of context are needed (raise ollama_num_ctx_min or free GPU "
        "memory).",
    },
    "done": {
        "de": "{checked}/{total} Elemente geprüft, {applied} Änderungen übernommen, {rejected} von der QA verworfen.",
        "en": "{checked}/{total} elements checked, {applied} changes applied, {rejected} rejected by the QA.",
    },
}

_TEXTS["wait_stopped"] = {
    "de": "Warten auf das Claude-Limit vom Benutzer beendet",
    "en": "Waiting for the Claude usage limit was ended by the user",
}
_TEXTS["incomplete"] = {
    "de": "KI-Prüfung unvollständig: {checked}/{total} Elemente geprüft ({reason}).",
    "en": "AI review incomplete: {checked}/{total} elements checked ({reason}).",
}


def _lang() -> str:
    try:
        from samcloud.app.i18n import current_language

        code = str(current_language() or "en")[:2]
    except Exception:  # noqa: BLE001 - texts work without the UI
        code = "en"
    return code if code in ("de", "en") else "en"


def _text(key: str, **params: Any) -> str:
    entry = _TEXTS[key]
    template = entry.get(_lang(), entry["en"])
    try:
        return template.format(**params)
    except (KeyError, IndexError, ValueError):
        return template


# ------------------------------------------------------------------------------------------------------------- report


@dataclass
class ReviewReport:
    """Outcome of one automatic review (see the module doc); ``to_dict`` is what the report file and the UI get."""

    status: str = "skipped"  # "ok" | "skipped" | "failed" | "incomplete" | "no_changes"
    reason: str = ""
    stop_reason: str = ""
    stop_error_kind: str = ""
    provider: str = ""
    model: str = ""
    scope: str = ""
    focus: str = ""  # the project focus of this run as text (samcloud.assistant.focus)
    hints: list[str] = field(default_factory=list)  # the user's notes about the place, one per line
    hint_answers: dict[str, str] = field(default_factory=dict)  # {note number: what the AI says it did}
    hint_turns: int = 0  # answered requests of the review while there were notes
    hints_missed: dict[str, int] = field(default_factory=dict)  # {note number: of these, without the whole note}
    turns: int = 0
    applied_edits: int = 0  # element changes written to edits.json and applied
    history_rejected_edits: int = 0
    rejected_edits: int = (
        0  # element changes dropped by the QA (or refused by the history)
    )
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None
    seconds: float = 0.0  # without the waiting time
    limit_wait_seconds: float = 0.0  # waited for the reset of the subscription's usage limit
    limit_waits: list[dict[str, Any]] = field(default_factory=list)  # {resets_at, seconds, outcome}
    summary: str = ""
    context_overflows: int = (
        0  # turns that ended with a context error (the budget keeps this at 0)
    )
    # systematic pass (addendum fields, defaults keep older readers working)
    elements_total: int = 0
    elements_checked: int = 0
    elements_unchecked: int = 0
    open_elements: list[str] | None = None  # ids nobody checked yet (None = the review never got that far)
    cloud_unreadable: bool = False  # the visibility check had no point cloud: removals were refused
    plan_basis: str = ""  # hash of the automatic plan the ids belong to
    continued_from: str = ""  # start time of the review this one continued
    geometry_fixed: int = 0
    type_changed: int = 0
    deleted: int = 0
    added: int = 0
    photos_used: int = 0
    elements: list[dict[str, Any]] = field(
        default_factory=list
    )  # {id, type_before, type_after, action, reason}
    suggestions: list[str] = field(
        default_factory=list
    )  # what the AI would change but no tool can do
    edit_ids: list[str] = field(default_factory=list)
    adaptive_limits: dict[str, int] = field(default_factory=dict)
    checklist: list[dict[str, Any]] = field(default_factory=list)
    batches: int = 0
    time_limit_s: float = (
        0.0  # total time limit of this run (computed from the objects, or the override)
    )
    photos_enabled: bool = (
        False  # photo evidence was available (model sees images and photos are on)
    )
    kind: str = ""
    # round 2: tool use of the run (photo_calls = element_photos / photos_at calls, photos_used = pictures delivered)
    tool_calls: int = 0
    tool_errors: int = 0
    tool_error_details: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    photo_calls: int = 0
    doubtful: int = 0
    context_tokens: int = 0  # context window the batches were planned for
    ollama_context: dict[str, Any] = field(
        default_factory=dict
    )  # Ollama: the GPU memory / num_ctx plan of the run
    batch_size: int = 0
    cost_kind: str = ""  # "api" | "subscription_equivalent" | "local" | ""
    notes: list[str] = field(default_factory=list)
    shape_probes: list[str] = field(default_factory=list)  # Furniture probed automatically before the turns
    wall_guard: dict[str, Any] = field(default_factory=dict)  # Furniture moved out of walls after the edits
    stalls: list[dict[str, Any]] = field(
        default_factory=list
    )  # {batch, phase, tool, args_summary, seconds}
    stall_count: int = 0
    started_at: str = ""
    # round 3, the self-improving review (samcloud.assistant.review_learning): the quality score ("Prüfsumme", 0-100)
    # before / after (None without the quality package), the checks that failed, the lessons and the helper scripts
    score_before: float | None = None
    score_after: float | None = None
    score_incomplete: list[str] = field(default_factory=list)  # checks the time limit cut off: not compared
    # P1c: the two headline values of the scorecard (realism = point cloud + photos, hygiene = formal checks)
    realism_before: float | None = None
    realism_after: float | None = None
    hygiene_before: float | None = None
    hygiene_after: float | None = None
    failing_before: list[dict[str, Any]] = field(
        default_factory=list
    )  # {id, title_de, title_en, weight, score, ...}
    failing_after: list[dict[str, Any]] = field(default_factory=list)
    lessons_used: int = 0  # lessons of earlier projects that were in the prompt
    lessons_added: list[dict[str, Any]] = field(
        default_factory=list
    )  # {id, text} of the rules this run learned
    scripts_used: dict[str, Any] = field(
        default_factory=dict
    )  # {script name: counters}
    scripts_adopted: list[str] = field(
        default_factory=list
    )  # scripts that became permanent tools in this run
    # P1e visual flow: photo realism of the model (0..100, the measured state), overlays sent, the todo list of the
    # visual pass and the edits the check loop took back; P5: the provider profile the run used
    visual_flow: bool = False
    realism_photo_before: float | None = None
    realism_photo_after: float | None = None
    # mean photo agreement of the measured elements (0..100, samcloud.assistant.photo_compare) before / after the review
    photo_agreement_before: float | None = None
    photo_agreement_after: float | None = None
    overlay_images: int = 0  # overlay photos / contact-sheet tiles the model got (all passed the privacy blur)
    todo_items: int = 0
    todo: list[dict[str, Any]] = field(default_factory=list)  # {id, issue, priority} of the visual pass
    todo_fixed: int = 0  # todo items whose element the review changed
    score_incomplete: list[str] = field(default_factory=list)  # quality checks the time limit cut off (start or end)
    check_loop_rollbacks: int = 0  # history edits the check loop took back (an element's realism fell)
    check_loop: list[dict[str, Any]] = field(default_factory=list)  # {turn, label, element, before, after}
    provider_profile: dict[str, Any] = field(default_factory=dict)
    profile_reductions: list[str] = field(default_factory=list)
    # P4: the persistent session of the open final turn that the chat continues (samcloud.assistant.review_session):
    # {"provider", "model", "session_ids", "resumable", "summary_chars", "file"} -- no secrets
    session: dict[str, Any] = field(default_factory=dict)
    # the steps before the first model call with their duration in seconds (setup, tournament, realism, planning,
    # privacy_masks, dossiers, total) and the outcome of the privacy-mask pre-step -- what a hang guard report needs
    prestep_seconds: dict[str, float] = field(default_factory=dict)
    privacy: dict[str, Any] = field(default_factory=dict)
    # Calls per tool name, the summed tool budget of the turns (samcloud.assistant.tool_budget.merge_budget: pools,
    # used, refused calls per tool), the applied edits by evidence (photo | points | mixed), the history records
    # (batches) and their ops that stay applied (applied_edits counts element changes), the elements the score guard
    # kept on the strength of their photos / refused by a hard limit, and the missing-furniture work list
    tool_counts: dict[str, int] = field(default_factory=dict)
    tool_budget: dict[str, Any] = field(default_factory=dict)
    edits_by_evidence: dict[str, int] = field(default_factory=dict)
    applied_ops: int = 0
    applied_batches: int = 0
    edits_photo_verified: int = 0  # photo / mixed ops a photo tool measured (only these count for the photo acceptance)
    photo_accepted: list[dict[str, Any]] = field(default_factory=list)
    photo_vetoed: list[dict[str, Any]] = field(default_factory=list)
    missing_furniture: int = 0
    # Every photo / mixed edit with its result (accepted / vetoed with the check / not_checked with the reason) and
    # the system-led photo phase (samcloud.assistant.photo_phase: candidates, answers, system calls outside the budget)
    photo_not_checked: list[dict[str, Any]] = field(default_factory=list)
    photo_review: list[dict[str, Any]] = field(default_factory=list)
    photo_phase: dict[str, Any] = field(default_factory=dict)
    # Depth evidence of the photo / depth edits ({available, reason | source, views_used, edits_supported, ...}),
    # the self-learned tools ({created, used_from_library, promoted, retired}), the attempts per target (variants,
    # best values, reasons of the dropped ones, the model's own verdict) and the DXF = IFC consistency of the re-export
    depth_evidence: dict[str, Any] = field(default_factory=dict)
    learned_tools: dict[str, Any] = field(default_factory=dict)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    dxf_ifc_consistency: dict[str, Any] = field(default_factory=dict)
    # The gate repair rounds before the end gate ({enabled, rounds, calls_used, findings: [{id, check, before, after,
    # elements, turns, answer, outcome}], fixed, kept, undone}) and every end-gate take-back ({edit_id, turn, label,
    # elements, reason}) - enough to rebuild the state "all edits before the end gate"
    gate_repair: dict[str, Any] = field(default_factory=dict)
    end_gate_undone: list[dict[str, Any]] = field(default_factory=list)
    # The scale check from known dimensions (samcloud.assistant.scale_check), the coverage of the elements
    # (reviewed / lean / skipped with reasons, samcloud.assistant.review_priority), the comparison sheets
    # (samcloud.assistant.review_sheets), the QA rejections per turn ({label, rejected, findings}), the rejection table
    # (samcloud.assistant.rejections), the rules in the goal block and the tools (probe_mismatch, check_edit)
    scale_check: dict[str, Any] = field(default_factory=dict)
    coverage: dict[str, Any] = field(default_factory=dict)
    sheets: dict[str, Any] = field(default_factory=dict)
    rejection_log: list[dict[str, Any]] = field(default_factory=list)
    rejections: dict[str, Any] = field(default_factory=dict)
    rules_used: list[str] = field(default_factory=list)
    k8_tools: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return int(
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        for name in ("focus", "hints", "hint_answers", "hint_turns", "hints_missed"):
            if not data[name]:
                data.pop(name)
        data["total_tokens"] = self.total_tokens
        data["seconds"] = round(float(self.seconds), 1)
        data["limit_wait_seconds"] = round(float(self.limit_wait_seconds), 1)
        if self.cost_usd is not None:
            data["cost_usd"] = round(float(self.cost_usd), 6)
        return data


def _final_session_start(kind: str, scope: str, entries: dict[str, Any], todo: list[dict[str, Any]],
                         dossier_texts: dict[str, str] | None, realism_state: Any, report: ReviewReport,
                         compact: bool) -> tuple[Any, str]:
    """(session, compact summary) of the open final turn: a new persistent session that starts with the summary of the
    whole review (todo list, open doubts, changed objects, dossier index, last hotspots / overlays).  Never raises."""
    try:
        from samcloud.assistant import review_visual
        from samcloud.assistant.review_session import ChatSession, compact_summary

        hotspots: list[dict[str, Any]] = []
        if realism_state is not None:
            try:
                hotspots = review_visual.hotspot_rows(realism_state, 6 if compact else 12)
            except Exception:  # noqa: BLE001 - the summary works without them
                hotspots = []
        fixed = {key for key, value in entries.items()
                 if value.get("action") in ("geometry_fixed", "type_changed", "deleted")}
        doubts = [dict(value, id=key) for key, value in entries.items() if value.get("action") == "doubtful"]
        changed = {key: str(value.get("action")) for key, value in entries.items()
                   if value.get("action") not in ("checked", "doubtful", None)}
        score = {name: value for name, value in (("realism", report.realism_before), ("hygiene", report.hygiene_before),
                                                 ("photo realism", report.realism_photo_before)) if value is not None}
        summary = compact_summary(
            kind=kind, scope=scope, todo=[item for item in todo if item.get("id") not in fixed], doubts=doubts,
            dossier_index={key: str(value)[:80] for key, value in (dossier_texts or {}).items()},
            hotspots=hotspots, overlays=int(report.overlay_images or 0), score=score, changed=changed)
        if compact and len(summary) > COMPACT_SUMMARY_CHARS:  # a small context window keeps room for the final turn
            summary = summary[: COMPACT_SUMMARY_CHARS - 3] + "..."
        text = ("REVIEW SUMMARY (the whole review so far; this session is kept, the user's chat continues it):\n"
                + summary)
        return ChatSession(), text
    except Exception as error:  # noqa: BLE001 - the final turn runs without the persistent session
        LOGGER.info("assistant review: final session not prepared (%s)", type(error).__name__)
        return None, ""


def _final_session_store(project: Path, scope: str, kind: str, report: ReviewReport, provider: Any, session: Any,
                         summary: str, log: Any) -> None:
    """Persist the final turn's session and summary for the chat (``review_session.json``) and in the report."""
    if session is None or not summary:
        return
    try:
        from samcloud.assistant import review_session

        resumable = bool(session.session_id) and review_session.supports_resume(provider)
        name = report.provider or review_session.provider_name(provider)
        record = review_session.remember_review(
            project, scope, kind=kind, provider=name, model=report.model,
            session_id=session.session_id if resumable else "", tools=session.tools, summary=summary)
        report.session = {"provider": name, "model": report.model,
                          "session_ids": [session.session_id] if session.session_id else [],
                          "resumable": resumable, "summary_chars": len(summary),
                          "file": review_session.FILENAME if record is not None else ""}
        if callable(log):
            log(f"final session: {'kept for the chat' if resumable else 'summary kept for the chat'} "
                f"({len(summary)} characters)")
    except Exception as error:  # noqa: BLE001 - the report stands without it
        LOGGER.info("assistant review: final session not stored (%s)", type(error).__name__)


def report_path(project_dir: Path | str, scope: str) -> Path:
    safe = (
        "".join(char if char.isalnum() or char in "-_" else "_" for char in str(scope))
        or "level"
    )
    return Path(project_dir) / "reports" / f"ai_review_{safe}.json"


def _plan_basis(project: Path, scope: str, domain: Any) -> str:
    """Hash of the automatic plan below the edits: the ids of an earlier review only count for the same one."""
    from samcloud.assistant.history import History

    history = History(project, scope, domain.history_backend())
    return str(history.backend.semantic_hash(history.base_plan() or history.current_plan()))


def _earlier_review(project: Path, scope: str, basis: str) -> dict[str, Any] | None:
    """The last review of this level that got as far as its elements, when it belongs to this very plan."""
    try:
        runs = json.loads(report_path(project, scope).read_text(encoding="utf-8"))
        last = next(run for run in reversed(runs) if isinstance(run.get("open_elements"), list))
        return last if last.get("plan_basis") == basis else None
    except (OSError, ValueError, StopIteration, TypeError, AttributeError):
        return None


def _add_hint_answers(report: ReviewReport, answers: dict[str, str]) -> None:
    for number, answer in answers.items():
        if number.isdigit() and 0 < int(number) <= len(report.hints):
            seen = report.hint_answers.get(number, "")
            if answer not in seen:
                report.hint_answers[number] = f"{seen}; {answer}".lstrip("; ")[:400]


def _join_earlier(report: ReviewReport, earlier: dict[str, Any]) -> None:
    """The report of a continued review speaks for the whole level: what the earlier part checked and changed counts."""
    report.continued_from = str(earlier.get("started_at") or "")
    if report.open_elements is None:  # stopped before the first element: still the same ones
        report.open_elements = list(earlier["open_elements"])
        report.elements_total = len(report.open_elements)
        report.plan_basis = str(earlier.get("plan_basis") or "")
    for name in ("elements_total", "elements_checked", "geometry_fixed", "type_changed", "deleted", "added", "doubtful",
                 "applied_edits", "rejected_edits"):
        setattr(report, name, int(getattr(report, name) or 0) + int(earlier.get(name) or 0))
    report.elements_total -= len(earlier["open_elements"])  # they were part of the earlier total as well
    seen = {str(entry["id"]) for entry in report.elements}
    report.elements = sorted([*report.elements, *(entry for entry in earlier.get("elements") or [] if str(entry.get("id")) not in seen)],
                             key=lambda entry: str(entry["id"]))
    report.edit_ids = list(dict.fromkeys([*(earlier.get("edit_ids") or []), *report.edit_ids]))
    report.suggestions = list(dict.fromkeys([*(earlier.get("suggestions") or []), *report.suggestions]))
    if earlier.get("hints") == report.hints:  # edited notes: the old answers no longer belong to their numbers
        report.hint_turns += int(earlier.get("hint_turns") or 0)
        for number, count in (earlier.get("hints_missed") or {}).items():
            report.hints_missed[number] = report.hints_missed.get(number, 0) + int(count)
        later, report.hint_answers = report.hint_answers, {}
        _add_hint_answers(report, dict(earlier.get("hint_answers") or {}))
        _add_hint_answers(report, later)
    if report.status == "failed" and report.elements_checked > 0:
        report.status = "incomplete"
    elif report.status == "no_changes" and report.applied_edits > 0:
        report.status = "ok"


def _write_report(project_dir: Path, report: ReviewReport) -> Path | None:
    path = report_path(project_dir, report.scope)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        runs: list[Any] = []
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                runs = (
                    data
                    if isinstance(data, list)
                    else list(data.get("runs") or [])
                    if isinstance(data, dict)
                    else []
                )
            except (OSError, ValueError):
                runs = []
        runs.append(report.to_dict())
        runs = runs[-REPORT_KEEP:]
        handle, temporary = tempfile.mkstemp(
            prefix=".ai_review_", suffix=".json", dir=path.parent
        )
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(runs, stream, ensure_ascii=False, indent=1)
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        return path
    except OSError as error:
        LOGGER.warning(
            "assistant review: report not written (%s)", type(error).__name__
        )
        return None


# ------------------------------------------------------------------------------------------------------ setup / gates


def _load(settings: Any, creds: dict[str, Any] | None) -> tuple[Any, dict[str, Any]]:
    from samcloud.assistant.credentials import load_ai_credentials
    from samcloud.assistant.settings import load_settings

    return (settings if settings is not None else load_settings()), (
        creds if creds is not None else load_ai_credentials()
    )


def _ollama_installed() -> bool:
    if shutil.which("ollama"):
        return True
    local = os.environ.get("LOCALAPPDATA")
    return (
        bool(local) and (Path(local) / "Programs" / "Ollama" / "ollama.exe").is_file()
    )


def _size_hint(model: str) -> str:
    size = OLLAMA_SIZES_GB.get(model)
    if not size:
        return ""
    return f" (ca. {size} GB)" if _lang() == "de" else f" (about {size} GB)"


def consent_hint(settings: Any) -> str:
    """What to do when nobody has agreed yet that the chosen provider gets pictures and plan data ("" = agreed / local)."""
    from samcloud.assistant.settings import provider_label

    if getattr(settings, "consent_missing", False) is not True:
        return ""
    return _text("cloud_consent", provider=provider_label(str(settings.provider)))


def setup_hint(settings: Any = None, creds: dict[str, Any] | None = None) -> str | None:
    """What the user has to do before the configured AI can run (German / English), or None when it is ready.

    Ollama: not installed / not running / model not pulled; Claude subscription: SDK or claude CLI missing; API-key
    providers: key missing.  Asks the local Ollama server (short timeout); never raises."""
    try:
        settings, creds = _load(settings, creds)
        from samcloud.assistant.settings import (
            OLLAMA_DEFAULT_MODEL,
            effective_model,
            provider_label,
        )

        provider = str(getattr(settings, "provider", "") or "")
        if provider == "ollama":
            from samcloud.assistant.providers.base import ProviderError, get_provider

            model = effective_model(settings, creds) or OLLAMA_DEFAULT_MODEL
            ollama = get_provider("ollama", settings, creds)
            ollama.timeout = 5.0
            try:
                models = ollama.list_models()
            except ProviderError:
                return (
                    _text("ollama_down")
                    if _ollama_installed()
                    else _text("ollama_missing", model=model)
                )
            names = {info.id for info in models}
            if model not in names and f"{model}:latest" not in names:
                return _text("model_missing", model=model, size=_size_hint(model))
            return None
        if provider == "other":
            from samcloud.assistant.providers.base import ProviderError, get_provider

            try:
                get_provider(provider, settings, creds)
            except (ValueError, ProviderError) as error:
                return str(error)
            return None if effective_model(settings, creds) else _text("no_model")
        if provider == "claude_code":
            from samcloud.assistant.providers.claude_code import find_cli, sdk_available

            if not sdk_available():
                return _text("claude_sdk")
            token = str(creds.get("claude_oauth_token") or "").strip()
            if (
                find_cli(
                    str(getattr(settings, "claude_cli_path", "") or "").strip() or None
                )
                is None
                and not token
            ):
                return _text("claude_cli")
            from samcloud.assistant.providers.claude_code import login_problem

            return login_problem(settings, creds) or None
        from samcloud.assistant.credentials import KEY_FIELDS

        if (
            provider in KEY_FIELDS
            and not str(creds.get(KEY_FIELDS[provider]) or "").strip()
        ):
            return _text("api_key", provider=provider_label(provider))
        if not effective_model(settings, creds):
            return _text("no_model")
        return None
    except Exception as error:  # noqa: BLE001 - a hint must never break a page or a job
        LOGGER.info("assistant review: setup check failed (%s)", type(error).__name__)
        return None


def review_settings_active(
    settings: Any = None, creds: dict[str, Any] | None = None
) -> tuple[bool, str]:
    """(True, "") when the automatic review should run; else (False, reason).  Reasons: AI off, review off, switched off
    by ``SAMCLOUD_AI_REVIEW=0``, settings read from disk inside a pytest run (tests never call a real model unless they
    pass settings), or a :func:`setup_hint` (what to install / start / enter)."""
    from samcloud.assistant.settings import review_enabled_by_env

    from_disk = settings is None
    if not review_enabled_by_env():
        return False, _text("env_off")
    if (
        from_disk
        and os.environ.get("PYTEST_CURRENT_TEST")
        and os.environ.get("SAMCLOUD_AI_REVIEW", "") != "1"
    ):
        return False, _text("tests")
    settings, creds = _load(settings, creds)
    if not bool(getattr(settings, "enabled", False)):
        return False, _text("disabled")
    if not bool(getattr(settings, "auto_review", True)):
        return False, _text("auto_off")
    hint = setup_hint(settings, creds)
    if hint:
        return False, hint
    return True, ""


# ------------------------------------------------------------------------------------------------------------- domain


def _domain(project: Path, scope: str, kind: str) -> Any:
    if kind == "indoor":
        from samcloud.assistant.domains.indoor import IndoorDomain

        return IndoorDomain(project, scope, mode="indoor")
    from samcloud.assistant.domains.registry import domain_for

    return domain_for(project, scope, mode="outdoor")


def _type_key(row: dict[str, Any]) -> str:
    return str(row.get("type") or row.get("kind") or "")


def _position(row: dict[str, Any]) -> tuple[float, float]:
    for key in ("position", "center", "centre"):
        value = row.get(key)
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            try:
                return float(value[0]), float(value[1])
            except (TypeError, ValueError):
                continue
    if row.get("e") is not None and row.get("n") is not None:
        try:
            return float(row["e"]), float(row["n"])
        except (TypeError, ValueError):
            pass
    return 0.0, 0.0


def make_batches(
    rows: list[dict[str, Any]], size: int, kind: str = "indoor"
) -> list[list[dict[str, Any]]]:
    """Rows grouped by type (walls, openings, furniture, ... in review order) and, inside a type, spatially (3 m cells,
    serpentine), cut into batches of at most ``size``; every row lands in exactly one batch."""
    size = max(1, int(size))
    order = TYPE_ORDER_INDOOR if kind == "indoor" else TYPE_ORDER_OUTDOOR
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("id") is None:
            continue
        key = _type_key(row)
        groups.setdefault(
            "opening" if key in ("door", "window", "passage") else key, []
        ).append(row)
    ordered = sorted(
        groups, key=lambda key: (order.index(key) if key in order else len(order), key)
    )
    batches: list[list[dict[str, Any]]] = []
    for key in ordered:
        items = groups[key]  # doors, windows and passages form one "opening" group

        def cell(row: dict[str, Any]) -> tuple[int, float]:
            x, y = _position(row)
            band = int(y // 3.0)
            return band, (x if band % 2 == 0 else -x)

        items = sorted(items, key=cell)
        for start in range(0, len(items), size):
            batches.append(items[start : start + size])
    return batches


# ---------------------------------------------------------------------------------------------------------- providers


def _summarize_arguments(arguments: Any) -> str:
    """Compact short text of tool call arguments for the heartbeat / stall report (at most ~160 characters)."""
    try:
        text = json.dumps(
            arguments, ensure_ascii=False, default=str, separators=(",", ":")
        )
    except (TypeError, ValueError):
        text = str(arguments)
    return text if len(text) <= 160 else text[:157] + "..."


def _now() -> float:
    """The clock of the time limit and the stall guard: neither a wait for the usage limit nor a sleeping computer counts."""
    from samcloud.assistant.limit_wait import working_clock

    return working_clock(time.monotonic())


class _DeadlineProvider:
    """Wraps a provider: no request starts after the deadline (``inf`` = none), every request's timeout ends at the
    deadline, and every request, answer and tool call updates ``heartbeat["t"]`` (the stall guard watches it).  The
    heartbeat also carries what the turn is doing (``phase`` / ``tool`` / ``args_summary``) for the stall report and the
    provider's own ``cancel`` hook so the stall guard can stop the hung work."""

    def __init__(
        self,
        inner: Any,
        deadline: float,
        heartbeat: dict[str, Any] | None = None,
        qa_keepalive_s: float = QA_KEEPALIVE_S,
    ) -> None:
        self._inner = inner
        self._deadline = deadline
        self._qa_keepalive_s = max(0.0, float(qa_keepalive_s))
        self._heartbeat = (
            heartbeat
            if heartbeat is not None
            else {
                "t": _now(),
                "phase": "model",
                "tool": "",
                "args_summary": "",
            }
        )
        self.abandoned = False

    def beat(
        self,
        phase: str | None = None,
        tool: str | None = None,
        args_summary: str | None = None,
    ) -> None:
        """Update the heartbeat: always the timestamp, and only the extras that were given."""
        self._heartbeat["t"] = _now()
        if phase is not None:
            self._heartbeat["phase"] = phase
        if tool is not None:
            self._heartbeat["tool"] = tool
        if args_summary is not None:
            self._heartbeat["args_summary"] = args_summary

    @contextlib.contextmanager
    def keep_alive(self, phase: str = "qa", limit_s: float | None = None) -> Any:
        """Keep the heartbeat alive while SAMcloud's own work runs (the QA after an answer): it is progress, not a hung
        model.  A ticker beats every :data:`KEEPALIVE_TICK_S` for at most ``limit_s`` (default ``review_qa_stall_s``,
        :data:`QA_KEEPALIVE_S`); a QA that runs longer stops beating, so the stall guard ends it with phase ``qa``.
        Nested use is fine (the outer phase comes back)."""
        limit = self._qa_keepalive_s if limit_s is None else max(0.0, float(limit_s))
        previous = self._heartbeat.get("phase", "model")
        stop = threading.Event()
        started = _now()

        def tick() -> None:
            while not stop.wait(KEEPALIVE_TICK_S):
                if self.abandoned or _now() - started > limit:
                    return
                self._heartbeat["t"] = _now()

        self.beat(phase)
        ticker = threading.Thread(target=tick, name="ai-review-keepalive", daemon=True)
        ticker.start()
        try:
            yield
        finally:
            stop.set()
            ticker.join(1.0)
            self.beat(previous)

    def cancel(self) -> None:
        """Stop the work of this turn: make the wrapper refuse further requests and cancel the inner provider too."""
        self.abandoned = True
        cancel = getattr(self._inner, "cancel", None)
        if callable(cancel):
            try:
                cancel()
            except Exception as error:  # noqa: BLE001 - cancelling is best effort
                LOGGER.info(
                    "assistant review: provider cancel failed (%s)",
                    type(error).__name__,
                )

    def tool_started(self, call: Any) -> None:
        """Non-agentic tool loop: record the tool call that is about to run (the stall report names it)."""
        name = str(getattr(call, "name", "") or "")
        self.beat(
            f"tool:{name}", name, _summarize_arguments(getattr(call, "arguments", {}))
        )

    def tool_finished(self, call: Any) -> None:
        """Non-agentic tool loop: the tool call is done, back to waiting for the model."""
        self.beat("model", "", "")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _remaining(self) -> float:
        from samcloud.app.i18n import t
        from samcloud.assistant.providers.base import ProviderTimeout

        remaining = self._deadline - _now()
        if self.abandoned or remaining <= 0.2:
            raise ProviderTimeout(t("assistant.settings.error.timeout", seconds=0))
        return remaining

    def chat(
        self,
        messages: Any,
        tools: Any,
        *,
        model: str,
        max_tokens: int,
        timeout: float,
        effort: str | None = None,
    ) -> Any:
        self.beat("model")
        extra = {"effort": effort} if effort else {}
        try:
            return self._inner.chat(
                messages,
                tools,
                model=model,
                max_tokens=max_tokens,
                timeout=min(float(timeout), self._remaining()),
                **extra,
            )
        finally:
            self.beat("model")

    def run_agent(
        self,
        system: Any,
        prompt: Any,
        tools: Any,
        handler: Any,
        *,
        timeout: float = 600.0,
        followup: Any = None,
        **kwargs: Any,
    ) -> Any:
        def beating_handler(call: Any) -> Any:
            self.beat(
                f"tool:{getattr(call, 'name', '')}",
                getattr(call, "name", ""),
                _summarize_arguments(getattr(call, "arguments", {})),
            )
            try:
                if self.abandoned:
                    raise RuntimeError("turn abandoned by the stall guard")
                return handler(call)
            finally:
                self.beat("model", "", "")

        def beating_followup(text: str) -> Any:
            # the followup is the QA of the answer (SAMcloud code, minutes for a large drone site): kept alive
            if self.abandoned:
                return None
            with self.keep_alive("qa"):
                value = followup(text)
            return None if self.abandoned else value

        self.beat("model")
        try:
            return self._inner.run_agent(
                system,
                prompt,
                tools,
                beating_handler if handler is not None else None,
                timeout=min(float(timeout), self._remaining()),
                followup=beating_followup if followup is not None else None,
                **kwargs,
            )
        finally:
            self.beat("model")


class _KeepAliveDomain:
    """Wraps a review domain for one turn: its ``run_qa`` (the outdoor CAD QA, minutes on a large drone site) runs inside
    the turn provider's :meth:`_DeadlineProvider.keep_alive`, so the stall guard does not take SAMcloud's own QA for a
    hung model (also for providers without an agentic followup).  Everything else goes to the wrapped domain."""

    def __init__(self, inner: Any, provider: _DeadlineProvider) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_provider", provider)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_inner"), name, value)

    def run_qa(self, *args: Any, **kwargs: Any) -> Any:
        inner = object.__getattribute__(self, "_inner")
        with object.__getattribute__(self, "_provider").keep_alive("qa"):
            return inner.run_qa(*args, **kwargs)


def _keepalive_domain(domain: Any, provider: _DeadlineProvider) -> Any:
    """``domain`` wrapped by :class:`_KeepAliveDomain` when it has its own ``run_qa`` (None / others unchanged)."""
    if domain is None or not callable(getattr(domain, "run_qa", None)):
        return domain
    return _KeepAliveDomain(domain, provider)


def _free_vram_gb() -> float | None:
    """GPU memory available to the review (GB): what nvidia-smi reports free plus what this process holds in torch's
    cache without using it (the pipeline steps before the review; :func:`samcloud.core.gpu_memory.release_cuda_memory`
    hands it back). None when the GPU is unknown."""
    try:
        from samcloud.core.gpu_memory import gpu_free_gb, releasable_gb

        free = gpu_free_gb()
        return None if free is None else free + releasable_gb()
    except Exception:  # noqa: BLE001 - unknown GPU
        return None


def _ollama_loaded(provider: Any) -> dict[str, float]:
    """``{model: GB on the GPU}`` of the models the Ollama server holds (``/api/ps``); ``{}`` when unknown."""
    try:
        loaded = getattr(provider, "loaded_models", None)
        if callable(loaded):
            return {
                name: float(item.get("vram_gb") or 0.0)
                for name, item in loaded().items()
            }
        from samcloud.assistant.providers.base import http_json

        data = http_json(
            "GET", f"{provider.base_url}/api/ps", timeout=5.0, not_found_is_model=False
        )
        return {
            str(item.get("name") or item.get("model")): float(
                item.get("size_vram") or item.get("size") or 0
            )
            / 1024**3
            for item in (data.get("models") or [])
            if isinstance(item, dict)
        }
    except Exception:  # noqa: BLE001 - unknown = not loaded
        return {}


def _available_gb(free_gb: float, loaded: Any) -> float:
    """Free GPU memory plus the memory of the models Ollama holds (it reuses / evicts idle models when it loads one)."""
    if isinstance(loaded, dict):
        return float(free_gb) + sum(
            max(0.0, float(value or 0.0)) for value in loaded.values()
        )
    return float(free_gb)


def _ollama_need_gb(provider: Any, item: Any, num_ctx: int, reserve_gb: float) -> float:
    from samcloud.assistant.providers.ollama import vram_need_gb

    size = int(
        getattr(item, "size_bytes", None) or OLLAMA_SIZES_GB.get(item.id, 0) * 1024**3
    )
    kv = None
    method = getattr(provider, "kv_bytes_per_token", None)
    if callable(method):
        try:
            kv = method(item.id)
        except Exception:  # noqa: BLE001 - generic estimate
            kv = None
    return vram_need_gb(item.id, size, int(num_ctx), kv) + float(reserve_gb)


def gpu_plan(
    provider: Any,
    model: str,
    models: list[Any],
    free_gb: float | None,
    loaded: Any,
    *,
    num_ctx_min: int | None = None,
    reserve_gb: float | None = None,
) -> tuple[str, bool, str]:
    """(model, fits, note) for an Ollama review: the configured model fits when it needs at most the GPU memory available
    to it with at least ``num_ctx_min`` tokens of context (or runs remotely / the GPU is unknown).  There is NEVER a
    switch to another (smaller) model: with less memory the same model gets a smaller context and smaller batches
    (:func:`ollama_context_plan`, :func:`review_budget`); when not even the floor fits, ``fits`` is False and ``note`` is
    the clear error the review stops with.

    ``free_gb`` must already count what this process can release (:func:`_free_vram_gb`); ``loaded`` is the
    ``{model: GB}`` of :func:`_ollama_loaded` (their memory counts as available: Ollama reuses / evicts them) or a plain
    set of loaded names (then a loaded model counts as fitting)."""
    from samcloud.assistant.providers.ollama import (
        DEFAULT_NUM_CTX_MIN,
        DEFAULT_VRAM_RESERVE_GB,
    )

    info = {item.id: item for item in models}.get(model)
    if info is None or getattr(info, "remote", False) or free_gb is None:
        return model, True, ""
    if model in (
        loaded or ()
    ):  # already loaded (another review / the chat): it fits, Ollama reuses it
        return model, True, ""
    floor = int(num_ctx_min or DEFAULT_NUM_CTX_MIN)
    reserve = DEFAULT_VRAM_RESERVE_GB if reserve_gb is None else float(reserve_gb)
    available = _available_gb(free_gb, loaded)
    need = _ollama_need_gb(provider, info, floor, reserve)
    if need <= available:
        return model, True, ""
    return (
        model,
        False,
        _text("gpu_full", model=model, free=available, need=need, floor=floor),
    )


_GPU_PLANS: dict[tuple[str, str], dict[str, Any]] = {}


def ollama_context_plan(
    provider: Any,
    model: str,
    models: list[Any],
    free_gb: float | None,
    loaded: Any,
    settings: Any,
) -> Any:
    """Fix the Ollama context of the review from the GPU memory available at its start (``plan_context`` of the
    adapter: the largest ``num_ctx`` from ``ollama_num_ctx_min`` to ``ollama_num_ctx_max`` that fits next to
    ``ollama_vram_reserve_gb``); None for adapters without it. A remote server / unknown GPU keeps the configured window."""
    method = getattr(provider, "plan_context", None)
    if not callable(method):
        return None
    info = {item.id: item for item in models}.get(model)
    size = getattr(info, "size_bytes", None) or (
        OLLAMA_SIZES_GB.get(model, 0) * 1024**3 or None
    )
    local = getattr(provider, "is_local", lambda: True)()
    remote = bool(getattr(info, "remote", False)) or not local
    available = None if free_gb is None or remote else _available_gb(free_gb, loaded)
    loaded_num_ctx = None
    if not remote and callable(getattr(provider, "loaded_models", None)):
        try:  # the model is loaded already: keep its context (a different num_ctx would reload it)
            loaded_num_ctx = (provider.loaded_models().get(model) or {}).get("num_ctx")
        except Exception:  # noqa: BLE001 - unknown = not loaded
            loaded_num_ctx = None
    kwargs = {"loaded_num_ctx": int(loaded_num_ctx)} if loaded_num_ctx else {}
    return method(
        model,
        free_gb=available,
        size_bytes=None if remote else size,
        num_ctx_min=int(getattr(settings, "ollama_num_ctx_min", 0) or 0) or None,
        num_ctx_max=int(getattr(settings, "ollama_num_ctx_max", 0) or 0) or None,
        reserve_gb=getattr(settings, "ollama_vram_reserve_gb", None),
        **kwargs,
    )


def last_gpu_plan(project_dir: Path | str, scope: str) -> dict[str, Any] | None:
    """The GPU / context plan of the last Ollama review of ``project_dir`` / ``scope`` in this process (for the report of
    the pipeline step: free GPU memory, num_ctx, estimate); None without one."""
    return _GPU_PLANS.get((str(Path(project_dir)), str(scope)))


# ---------------------------------------------------------------------------------------------------------- the review


def _usage_add(report: ReviewReport, result: Any) -> None:
    usage = result.usage
    report.input_tokens += int(usage.input_tokens or 0)
    report.output_tokens += int(usage.output_tokens or 0)
    report.cache_read_tokens += int(getattr(usage, "cache_read_tokens", 0) or 0)
    report.cache_write_tokens += int(getattr(usage, "cache_write_tokens", 0) or 0)
    if result.cost_usd is not None:
        report.cost_usd = (report.cost_usd or 0.0) + float(result.cost_usd)


def duration_text(seconds: float) -> str:
    """``"2 h 16 min"`` / ``"45 min"`` / ``"30 s"``."""
    seconds = int(round(max(0.0, float(seconds))))
    hours, rest = divmod(seconds, 3600)
    minutes = rest // 60
    if hours:
        return f"{hours} h {minutes} min"
    if minutes:
        return f"{minutes} min"
    return f"{seconds} s"


def seconds_per_object(settings: Any, provider: str | None = None) -> float:
    """Per-object time budget: ``review_seconds_per_object`` when > 0, else the provider default."""
    per = float(getattr(settings, "review_seconds_per_object", 0) or 0)
    if per <= 0:
        per = DEFAULT_SECONDS_PER_OBJECT
    return per


def time_limit(
    settings: Any, elements: int, provider: str | None = None, *, defects: int = 0
) -> tuple[float, str]:
    """(total seconds, log text) of a review: ``review_timeout_s`` when set (> 0), else
    the capped object budget plus time for measured defects and the final turn."""
    from samcloud.assistant.review_budget import AUTO_TIME_CAP_S

    override = float(getattr(settings, "review_timeout_s", 0) or 0)
    if override > 0:
        limit = max(MIN_REVIEW_TIMEOUT_S, override)
        return limit, _text("limit_override", text=duration_text(limit))
    per = seconds_per_object(settings, provider)
    final = float(getattr(settings, "review_final_turn_s", FINAL_TURN_S) or 0)
    final = FINAL_TURN_S if final <= 0 else final
    automatic = float(getattr(settings, "review_seconds_per_object", 0) or 0) <= 0
    extra = min(max(0, defects), 20) * per if automatic else 0
    cap = AUTO_TIME_CAP_S * min(3.0, max(1.0, int(elements) / 500.0))  # a very large project needs more than one night
    limit = min(cap, max(MIN_REVIEW_TIMEOUT_S, int(elements) * per + extra + final))
    text = _text("limit", count=int(elements), per=per, final=final + extra, text=duration_text(limit))
    if extra or limit == cap:
        text += f" (includes {extra:g} s for {defects} failing checks, capped at {cap / 3600:g} h)"
    return limit, text


def _run_watched(
    function: Callable[[], Any],
    heartbeat: dict[str, Any],
    stall_s: float,
    deadline: float = float("inf"),
    cancel: Callable[[], Any] | None = None,
    on_alive: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[bool, Any]:
    """(finished, value): ``function()`` on a daemon thread, watched by the stall guard: the hung provider is cancelled
    when nothing happened (no request / answer / tool call, see :class:`_DeadlineProvider`) for ``stall_s`` seconds, or
    the turn is abandoned at the optional ``deadline`` (+ grace).  The heartbeat carries the phase / tool / args of what
    the turn was doing (for the report) and the flags ``stall_detected`` / ``stalled_for`` / ``deadline_hit``.
    ``on_alive(heartbeat)`` (best effort) is called at most every ``ALIVE_FORWARD_S`` seconds, and only when the heartbeat
    advanced since the last call, so an outer hang guard sees a turn that works; a hung turn never triggers it."""
    box: dict[str, Any] = {}

    def worker() -> None:
        try:
            box["value"] = function()
        except BaseException as error:  # noqa: BLE001 - handed to the caller
            box["error"] = error

    heartbeat["t"] = _now()
    heartbeat["phase"] = "model"
    heartbeat["tool"] = ""
    heartbeat["args_summary"] = ""
    for flag in ("stall_detected", "stalled_for", "deadline_hit"):
        heartbeat.pop(flag, None)
    thread = threading.Thread(target=worker, name="ai-review-turn", daemon=True)
    thread.start()
    forwarded_beat = heartbeat["t"]
    forwarded_at = _now()
    while True:
        thread.join(POLL_S)
        if not thread.is_alive():
            break
        now = _now()
        if (
            on_alive is not None
            and heartbeat["t"] > forwarded_beat
            and now - forwarded_at >= ALIVE_FORWARD_S
        ):
            forwarded_beat = heartbeat["t"]
            forwarded_at = now
            try:
                on_alive(heartbeat)
            except Exception:  # noqa: BLE001 - liveness forwarding is best effort
                pass
        if now - heartbeat["t"] > stall_s:
            heartbeat["stall_detected"] = True
            heartbeat["stalled_for"] = now - heartbeat["t"]
            if callable(cancel):
                try:
                    cancel()
                except Exception as error:  # noqa: BLE001 - cancelling is best effort
                    LOGGER.info(
                        "assistant review: cancel failed (%s)", type(error).__name__
                    )
            thread.join(CANCEL_WAIT_S)
            if thread.is_alive():
                LOGGER.warning(
                    "assistant review: worker thread did not end after cancel (%.0f s)",
                    CANCEL_WAIT_S,
                )
            return False, None
        if now > deadline + THREAD_GRACE_S:
            heartbeat["deadline_hit"] = True
            return False, None
    if "error" in box:
        raise box["error"]
    return True, box.get("value")


def _element_rows(domain: Any, model: Any) -> list[dict[str, Any]]:
    rows = domain.element_list(model=model)
    return [
        dict(row) for row in rows if isinstance(row, dict) and row.get("id") is not None
    ]


def review_budget(provider: Any, info: Any, settings: Any, profile: Any = None) -> dict[str, int]:
    """``{"context_tokens", "batch_size", "photos_per_batch"}`` of a review for the model's context window.

    The window is what the adapter really uses (Ollama: its adaptive ``num_ctx``; Claude: the model's context).  A
    larger context means more photos per batch and, from :data:`LARGE_CONTEXT_TOKENS` on, more objects per batch
    (``review_batch_size`` up to ``review_batch_size_max``).  Unknown window: today's values."""
    from samcloud.assistant.agent import LEAN_REVIEW_WINDOW, context_budget, context_window

    base = max(1, int(getattr(settings, "review_batch_size", 6) or 6))
    largest = max(base, int(getattr(settings, "review_batch_size_max", 0) or base))
    window = context_window(provider, info, settings)
    if profile is not None:
        requested = max(profile.max_output_tokens, int(getattr(settings, "max_output_tokens", 0) or 0))
        profile.max_output_tokens = context_budget(window, requested).max_output
        if window < LEAN_REVIEW_WINDOW:
            profile.images_per_turn = min(profile.images_per_turn, 3)
            profile.images_per_call = min(profile.images_per_call, 1)
            profile.image_long_side = min(profile.image_long_side, 768)
            profile.compact = True
    size = base
    if window >= LARGE_CONTEXT_TOKENS:
        size = min(largest, base + int((window - LARGE_CONTEXT_TOKENS) // 40000) + 1)
    elif _window_reported(provider, info):  # a small real window: fewer objects, so batch + tool loop fit
        size = min(
            base,
            2
            if window < SMALL_CONTEXT_TOKENS
            else 4
            if window < MIDDLE_CONTEXT_TOKENS
            else base,
        )
    photos = int((window * 0.7 - BASE_CONTEXT_TOKENS) // PHOTO_TOKENS)
    return {
        "context_tokens": window,
        "batch_size": max(1, size),
        "photos_per_batch": max(
            MIN_PHOTOS_PER_BATCH, min(MAX_PHOTOS_PER_BATCH, photos)
        ),
    }


def _window_reported(provider: Any, info: Any) -> bool:
    """True when the adapter or the model reports its context window (not the assumed default of an unknown model)."""
    method = getattr(provider, "context_window_for", None)
    try:
        if callable(method) and int(method(info) or 0) > 0:
            return True
    except Exception:  # noqa: BLE001 - unknown
        pass
    return bool(getattr(info, "context_length", None))


def fit_budget_to_room(
    budget: dict[str, int], system: str, tools: list[Any], settings: Any
) -> dict[str, Any]:
    """Shrink ``budget`` (batch size, photos per batch; in place) so the tool loop of every batch keeps room in the context
    window next to the system rules with the goal block, the tool list (descriptions shortened like the turn does) and
    the batch question (:func:`samcloud.assistant.agent.review_context_plan`).  Fewer objects per batch while the room
    is below :data:`MIN_LOOP_ROOM_TOKENS`; photos take at most :data:`PHOTO_ROOM_SHARE` of the room.  Returns the plan."""
    from samcloud.assistant.agent import review_context_plan

    max_tokens = int(getattr(settings, "max_output_tokens", 4096) or 4096)
    size = max(1, int(budget["batch_size"]))
    while True:
        plan = review_context_plan(
            system,
            tools,
            PROMPT_TOKENS_BATCH + PROMPT_TOKENS_PER_OBJECT * size,
            int(budget["context_tokens"]),
            max_tokens,
        )
        if plan["room"] >= MIN_LOOP_ROOM_TOKENS or size <= 1:
            break
        size -= 1
    photos = int(max(0, plan["room"]) * PHOTO_ROOM_SHARE // PHOTO_TOKENS)
    budget["batch_size"] = size
    budget["photos_per_batch"] = max(
        MIN_PHOTOS_PER_BATCH,
        min(int(budget["photos_per_batch"]), MAX_PHOTOS_PER_BATCH, photos),
    )
    return {**plan, "batch_size": size, "photos_per_batch": budget["photos_per_batch"]}


def final_limits(window: int) -> dict[str, int]:
    """What the open final turn carries for a context window: doubtful objects listed, list items of the room check,
    changed objects named in the summary and tool calls (a small local window gets a shorter final turn)."""
    window = int(window or 0)
    if window <= 0 or window >= LARGE_CONTEXT_TOKENS:
        return {
            "doubtful": MAX_DOUBTFUL_LISTED,
            "list": 12,
            "changed": 80,
            "tool_calls": FINAL_TOOL_CALLS,
        }
    if window >= SMALL_CONTEXT_TOKENS:
        return {"doubtful": 20, "list": 8, "changed": 30, "tool_calls": 48}
    return {"doubtful": 10, "list": 5, "changed": 15, "tool_calls": 32}


def final_parts(
    kind: str, window: int
) -> list[tuple[str, tuple[str, ...], str] | None]:
    """The parts of the open final turn: one per topic (:data:`FINAL_PARTS`) for a known context window below
    :data:`FINAL_SPLIT_BELOW` (each part is its own turn and fits the window), else ``[None]`` = one turn over all."""
    window = int(window or 0)
    if 0 < window < FINAL_SPLIT_BELOW:
        return list(FINAL_PARTS["outdoor" if kind == "outdoor" else "indoor"])
    return [None]


def _entry_type(entry: dict[str, Any]) -> str:
    return str(entry.get("type_before") or entry.get("type_after") or "").split(":", 1)[
        0
    ]


def tool_call_limit(objects: int, *, defects: int = 0) -> int:
    """Tool calls one batch of ``objects`` may make (measure, several photos and the edits of every object); every
    difficult one (``defects``: failing check, measured shell finding, stair) gets four more."""
    return int(
        min(
            MAX_TOOL_CALLS,
            TOOL_CALLS_BASE + TOOL_CALLS_PER_OBJECT * max(1, int(objects)) + 4 * min(8, max(0, defects)),
        )
    )


def _room_index(base: Any, kind: str) -> list[tuple[str, str, Any]]:
    """(room id, name, polygon in plan metres) of an indoor plan; empty outdoors / without rooms."""
    if kind != "indoor":
        return []
    try:
        from samcloud.assistant.review_tools_rooms import _room_polygon_m

        return [
            (room.id, str(room.name), polygon)
            for room in base.rooms
            if (polygon := _room_polygon_m(base, room)) is not None
        ]
    except Exception:  # noqa: BLE001 - the room context is optional
        return []


def _batch_context(
    rows: list[dict[str, Any]], rooms: list[tuple[str, str, Any]]
) -> dict[str, Any]:
    """Batch context of an indoor batch: the room(s) each object lies in / at (written into the rows as ``room``) and
    the list of those rooms."""
    if not rooms:
        return {}
    from shapely.geometry import Point

    used: dict[str, str] = {}
    for row in rows:
        if _type_key(row) == "room":
            continue
        x, y = _position(row)
        point = Point(x, y)
        near = [
            (room_id, name)
            for room_id, name, polygon in rooms
            if polygon.distance(point) <= 0.35
        ]
        if near:
            row["room"] = [room_id for room_id, _name in near][:3]
            used.update(dict(near[:3]))
    return (
        {"rooms": [{"id": room_id, "name": name} for room_id, name in used.items()]}
        if used
        else {}
    )


def _fits(
    domain: Any, model: Any, ids: list[str], cloud: Any, kind: str
) -> dict[str, Any]:
    """Pre-computed ``element_fit`` of the batch elements (indoor plan or outdoor site); errors: empty."""
    try:
        from samcloud.assistant.tools import compact

        if kind == "indoor":
            from samcloud.assistant.review_tools import element_fit
        else:
            from samcloud.assistant.review_tools_outdoor import (
                element_fit_outdoor as element_fit,
            )

        ctx = domain.tool_context(model, tier="full")
        if cloud is not None:
            ctx.cloud = cloud
        result = {}
        for element_id in ids:
            try:
                result[element_id] = compact(
                    element_fit(ctx, element_id), digits=3, max_list=8
                )
            except Exception as error:  # noqa: BLE001 - the model can still measure itself
                result[element_id] = {"error": type(error).__name__}
        return result
    except Exception as error:  # noqa: BLE001 - no metrics, the model measures
        LOGGER.info(
            "assistant review: element_fit unavailable (%s)", type(error).__name__
        )
        return {}


def _batch_payload(
    rows: list[dict[str, Any]], fits: dict[str, Any]
) -> list[dict[str, Any]]:
    from samcloud.assistant.tools import compact

    payload = []
    for row in rows:
        item = compact(
            {
                key: value
                for key, value in row.items()
                if key not in ("outline", "footprint", "mesh")
            },
            digits=3,
            max_list=6,
        )
        fit = fits.get(str(row["id"]))
        if fit:
            item["fit"] = {
                key: value for key, value in fit.items() if key not in ("id",)
            }
        payload.append(item)
    return payload


def _actions(proposal: Any) -> dict[str, tuple[str, str | None]]:
    """{element id: (action, new type)} of a proposal's ops and changes."""
    result: dict[str, tuple[str, str | None]] = {}
    for op in getattr(proposal, "ops", []) or []:
        name = str(getattr(op, "op", "") or "")
        target = getattr(op, "target", None)
        params = getattr(op, "params", {}) or {}
        if not target:
            continue
        if name in TYPE_OPS:
            new_type = str(params.get("kind") or "") or None
            if name == "convert_wall_to_furniture":
                new_type = f"furniture:{params.get('kind')}"
            elif name.startswith("convert_") and "_to_" in name:
                new_type = name.rsplit("_to_", 1)[-1]
            result[str(target)] = ("type_changed", new_type)
        elif name.startswith("delete_"):
            result[str(target)] = ("deleted", None)
        else:
            result.setdefault(str(target), ("geometry_fixed", None))
    converted = {
        str(target)
        for target, (action, _new_type) in result.items()
        if action == "type_changed"
    }
    for change in getattr(proposal, "changes", []) or []:
        element_id = str(getattr(change, "element_id", "") or "")
        what = str(getattr(change, "change", "") or "")
        note = str(getattr(change, "note", "") or "")
        source_id = (
            note.rsplit(" ", 1)[-1].strip()
            if what == "added" and " from " in note
            else ""
        )
        if source_id and source_id in converted and source_id in result:
            # the element another one became (wall -> furniture, fence <-> site wall): reported on the source's line
            action, new_type = result[source_id]
            result[source_id] = (action, f"{new_type} ({element_id})")
            continue
        if not element_id or element_id in result:
            continue
        if what == "added":
            result[element_id] = (
                "added",
                str(getattr(change, "kind", "") or "") or None,
            )
        elif what == "removed":
            result[element_id] = ("deleted", None)
    return result


def _final_context(
    domain: Any,
    kind: str,
    cloud: Any,
    entries: dict[str, dict[str, Any]],
    limits: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Data of the open final turn: the doubtful objects of the pass and, indoors, the room check of every room and the
    storey (floor / ceiling coverage, open outline stretches, floor without a room); outdoors the object counts."""
    context: dict[str, Any] = {}
    limits = limits or final_limits(0)
    doubtful = [
        {
            "id": entry["id"],
            "type": entry.get("type_before") or "",
            "reason": entry.get("reason") or "",
        }
        for entry in entries.values()
        if entry.get("action") == "doubtful"
    ]
    if doubtful:
        context["doubtful"] = doubtful[: limits["doubtful"]]
    try:
        current = domain.load_base()
        if kind == "indoor":
            from samcloud.assistant.review_tools_rooms import room_check
            from samcloud.assistant.tools import compact

            ctx = domain.tool_context(current, tier="full")
            if cloud is not None:
                ctx.cloud = cloud
            context["room_check"] = compact(
                room_check(ctx), digits=2, max_list=limits["list"]
            )
            from samcloud.assistant import shell_findings

            shell = shell_findings.measure(current)
            if shell:
                context["shell"] = shell[: limits["list"]]
        else:
            counts: dict[str, int] = {}
            for row in _element_rows(domain, current):
                counts[_type_key(row)] = counts.get(_type_key(row), 0) + 1
            context["counts"] = counts
    except Exception as error:  # noqa: BLE001 - the final turn still runs with what it has
        LOGGER.info(
            "assistant review: final context incomplete (%s)", type(error).__name__
        )
    return context


def _settings_for_review(settings: Any, model: str, photos: bool) -> Any:
    """The settings of a review turn (``max_tool_calls`` is set per batch from its size, see :func:`tool_call_limit`)."""
    turn = copy.copy(settings)
    turn.model = model
    turn.full_control = (
        True  # the review always applies directly after the QA (also with Ollama)
    )
    turn.text_only = not photos
    turn.cost_limit_request_usd = (
        0.0  # the review is limited per project / day, not per request
    )
    turn.max_tool_calls = MAX_TOOL_CALLS_PER_BATCH
    turn.context_history_turns = 0
    turn.allow_unknown_price = True
    return turn


def _storey_facts(domain: Any, base: Any, kind: str) -> dict[str, Any]:
    if kind != "indoor":
        crs = getattr(getattr(base, "settings", None), "crs", None)
        if crs is not None and crs.name == "LOCAL":
            return {"coordinates": "LOCAL", "scale": base.derived["samcloud_frame"]["ScaleSource"]}
        return {}
    try:
        upm = float(base.units_per_metre or 1.0)
        storey = None
        if base.ceiling_z is not None and base.ceiling_z > base.floor_z:
            storey = round((float(base.ceiling_z) - float(base.floor_z)) / upm, 3)
        return {"floor": 0.0, "ceiling": storey}
    except Exception:  # noqa: BLE001 - facts are optional
        return {}


PRIVACY_PRESTEP_S = 240.0  # minimum automatic time budget of the privacy-mask pre-step (setting privacy_prestep_s)
# Measured (indoor project 122 photos, drone test project 127 photos): ~22-27 s model start, then 3.5-3.8 s per mask -> 30 s + 4 s per photo.
PRIVACY_STARTUP_S = 30.0
PRIVACY_PER_PHOTO_S = 4.0
PRIVACY_PRESTEP_MAX_S = 900.0
PRIVACY_HEARTBEAT_S = 15.0  # a progress line (= liveness signal for the hang guard) at most this often


def _privacy_views(realism_state: Any) -> list[str]:
    """The view names whose photos the visual flow can send (overlays, contact sheets): the measured photos of the
    realism state, hotspot views (worst first) before the rest.  Empty without a realism state."""
    if realism_state is None:
        return []
    try:
        state = realism_state.state
        names: list[str] = []
        result = getattr(state, "result", None)
        spots = list(getattr(result, "hotspots", None) or []) if result is not None else []
        for spot in spots:
            name = spot.get("view") if isinstance(spot, dict) else getattr(spot, "view", None)
            if name:
                names.append(str(name))
        names.extend(str(view.name) for view in getattr(state, "views", None) or [])
        return list(dict.fromkeys(names))
    except Exception as error:  # noqa: BLE001 - without the list the photos are masked on demand / withheld
        LOGGER.info("assistant review: measured photo list unavailable (%s)", type(error).__name__)
        return []


def privacy_prestep_budget(settings: Any, photos: int) -> tuple[float, str]:
    """(budget s, how it was derived).  A ``privacy_prestep_s`` > 0 is a fixed budget; otherwise
    clamp(startup + per-photo x photos, PRIVACY_PRESTEP_S, PRIVACY_PRESTEP_MAX_S).  Only the time changes: photos
    whose mask is not built in time are still withheld (fail-closed)."""
    fixed = float(getattr(settings, "privacy_prestep_s", 0) or 0)
    if fixed > 0:
        return fixed, "setting privacy_prestep_s"
    wanted = PRIVACY_STARTUP_S + PRIVACY_PER_PHOTO_S * photos
    budget = min(PRIVACY_PRESTEP_MAX_S, max(PRIVACY_PRESTEP_S, wanted))
    return budget, f"auto: {PRIVACY_STARTUP_S:.0f} s + {PRIVACY_PER_PHOTO_S:g} s x {photos} photos, {PRIVACY_PRESTEP_S:.0f}-{PRIVACY_PRESTEP_MAX_S:.0f} s"


def _prepare_privacy(
    project: Path,
    settings: Any,
    realism_state: Any,
    log: Callable[[str], None],
    report: Any,
) -> dict[str, Any]:
    """Privacy-mask pre-step of the review: masks for the measured photos of the visual flow only (never for every
    project image), worst views first, within ``privacy_prestep_s``.  A progress line every
    :data:`PRIVACY_HEARTBEAT_S` keeps the hang guard informed.  Views left over are masked on demand later or their
    photos are withheld (fail-closed).  Never raises; returns the summary stored in ``report.privacy``."""
    views = _privacy_views(realism_state)
    budget, derived = privacy_prestep_budget(settings, len(views))
    summary: dict[str, Any] = {"requested": len(views), "budget_s": round(budget, 1)}
    if not views:
        note = "privacy masks: no measured photos to prepare; dossier / tool photos are masked on demand (fail-closed)"
        log(note)
        report.notes.append(note)
        summary["status"] = "none"
        return summary
    started = time.monotonic()
    last = {"at": started}

    def heartbeat(done: int, total: int, built: int) -> None:
        now = time.monotonic()
        if now - last["at"] >= PRIVACY_HEARTBEAT_S:
            last["at"] = now
            log(f"privacy masks: {done}/{total} processed, {built} built, {now - started:.0f} s")

    log(f"privacy masks: preparing {len(views)} measured photos (budget {budget:.0f} s, {derived})")
    try:
        from samcloud.assistant.visual.privacy_masks import ensure_privacy_masks

        privacy = ensure_privacy_masks(
            project,
            views,
            min_gpu_gb=float(getattr(settings, "privacy_min_gpu_gb", 0) or 0) or None,
            deadline=started + budget,
            heartbeat=heartbeat,
        )
    except Exception as error:  # noqa: BLE001 - the fail-closed photo path still withholds what it cannot mask
        LOGGER.warning("assistant review: privacy mask pre-step failed (%s: %s)", type(error).__name__, error)
        privacy = {"status": "failed", "reason": type(error).__name__}
    summary.update(
        {
            "status": privacy.get("status", "?"),
            "built": int(privacy.get("built", 0) or 0),
            "reused": int(privacy.get("reused", 0) or 0),
            "missing": len(privacy.get("missing") or []),
            "skipped": len(privacy.get("skipped") or []),
            "seconds": round(time.monotonic() - started, 1),
        }
    )
    if privacy.get("reason"):
        summary["reason"] = str(privacy["reason"])[:300]
    note = (
        f"privacy masks: {summary['status']} ({summary['built']} built, {summary['reused']} reused"
        + (f", {summary['missing']} missing" if summary["missing"] else "")
        + f") for {len(views)} measured photos in {summary['seconds']:.0f} s"
        + (f" – {summary['reason']}" if summary.get("reason") else "")
    )
    log(note)
    report.notes.append(note)
    return summary


DOSSIER_TIME_SHARE = (
    0.15  # share of the review time limit the dossiers may take before the first turn
)
DOSSIER_MAX_S = 240.0
CLUSTERS_IN_PROMPT = {"lean": 10, "full": 25}


def _prepare_dossiers(
    project: Path,
    scope: str,
    kind: str,
    domain: Any,
    base: Any,
    settings: Any,
    timeout: float,
    photos: bool,
    log: Callable[[str], None],
    report: Any,
    card: Any = None,
    session: Any = None,
    splat_images: dict[str, list[tuple[str, bytes]]] | None = None,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Build the object dossiers of the model (cached; photos only for a model that sees images) within
    min(DOSSIER_TIME_SHARE x time limit, DOSSIER_MAX_S); returns ({id: compact text}, cluster rows).  Setting
    ``review_dossiers`` False switches it off; any failure only costs the dossiers.  ``session`` is the open
    :class:`~samcloud.assistant.visual.privacy_masks.PrivacySession`: its deadline is set to the dossier deadline, so
    on-demand privacy masks never run past it (photos without a mask are withheld)."""
    if not bool(getattr(settings, "review_dossiers", True)):
        return {}, []
    try:
        from samcloud.assistant.dossier import DossierBuilder, adapter_for, public_row
        from samcloud.assistant.dossier.build import quality_findings

        seconds = float(getattr(settings, "review_dossier_seconds", 0) or 0) or min(
            DOSSIER_MAX_S, DOSSIER_TIME_SHARE * timeout
        )
        adapter = adapter_for(
            project, scope, kind, base, cloud_loader=domain.cloud_loader(base)
        )
        # dossier photos: the privacy masks of exactly the picked views are built on demand inside the photo selection
        # (samcloud.assistant.photos, fail-closed), within the open privacy session and bounded by the dossier time
        deadline = time.monotonic() + max(5.0, seconds)
        if session is not None:
            session.deadline = deadline
        built_before = 0 if session is None else int(session.built)
        skipped_before = 0 if session is None else int(session.skipped)
        builder = DossierBuilder(
            adapter, photos=photos, log=log, quality=quality_findings(card)
        )
        built = builder.build_all(deadline=deadline)
        if photos and splat_images is not None:
            from samcloud.assistant.dossier import dossier_dir

            for key, dossier in built["dossiers"].items():
                for view in dossier.get("splats", []):
                    try:
                        image = (dossier_dir(project, scope, key) / view["file"]).read_bytes()
                    except OSError:
                        continue
                    splat_images.setdefault(key, []).append((view["view"], image))
        if session is not None and photos:
            withheld = int(session.skipped) - skipped_before
            note = (
                f"privacy masks for dossier photos: {int(session.built) - built_before} built on demand"
                + (f", {withheld} withheld (time budget)" if withheld else "")
            )
            log(note)
            report.notes.append(note)
        texts = {
            key: str(value.get("text") or "")
            for key, value in built["dossiers"].items()
        }
        clusters = [public_row(row) for row in built["clusters"]]
        for row in clusters:
            row.pop("ring", None)
        stats = built["stats"]
        report.notes.append(
            f"dossiers: {stats.get('built', 0)} built, {stats.get('cached', 0)} cached, {len(clusters)} "
            f"unmodelled clusters, {stats.get('bytes', 0) / 1e6:.1f} MB, {stats.get('seconds', 0):.0f} s"
        )
        return texts, clusters
    except Exception as error:  # noqa: BLE001 - the review runs without dossiers
        LOGGER.warning(
            "assistant review: dossiers unavailable (%s: %s)",
            type(error).__name__,
            error,
        )
        return {}, []


def _project_type(project: Path, kind: str) -> str:
    if kind == "outdoor":
        return "outdoor drone survey"
    try:
        from samcloud.core.configuration import load_yaml

        data = load_yaml(project / "project.samcloud.yml") or {}
        acquisition = str((data.get("acquisition") or {}).get("type") or "")
    except Exception:  # noqa: BLE001 - the type is informative only
        acquisition = ""
    if "360" in acquisition or "pano" in acquisition:
        return "indoor 360 panorama scan"
    if "video" in acquisition or "phone" in acquisition:
        return "indoor phone video scan"
    return f"indoor scan ({acquisition})" if acquisition else "indoor scan"


def run_review(
    project_dir: Path,
    scope: str,
    *,
    kind: str,
    settings: Any = None,
    creds: dict[str, Any] | None = None,
    logger: Callable[[str], Any] = print,
    progress: Callable[[float, str], None] | None = None,
    only_open: bool = False,
) -> ReviewReport:
    """Systematic AI review of one level (indoor) or the site (outdoor); see the module doc.  Never raises.
    ``only_open``: continue the last review of this plan with the elements it left open (all when there is none)."""
    from datetime import datetime, timezone

    project = Path(project_dir)
    started = _now()
    focus = project_focus.load(project)
    report = ReviewReport(
        scope=str(scope),
        kind=str(kind),
        focus=project_focus.summary(focus),
        hints=project_focus.hint_lines(focus),
        started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )

    def log(message: str) -> None:
        try:
            logger(f"[AI review] {message}")
        except Exception:  # noqa: BLE001 - logging must not break the review
            LOGGER.info("[AI review] %s", message)

    holder: dict[str, Any] = {"only_open": only_open}
    try:
        _review(
            project,
            str(scope),
            str(kind),
            settings,
            creds,
            report,
            log,
            progress,
            started,
            holder,
        )
    except Exception as error:  # noqa: BLE001 - the CAD export must continue
        LOGGER.exception("assistant review failed (%s)", type(error).__name__)
        report.status = "failed"
        report.reason = _text("unexpected", detail=type(error).__name__)
    learning = holder.get("learning")
    if (
        learning is not None
    ):  # score after, records, lessons, script outcomes (also after a failed / stopped review)
        try:
            if holder.get("tournament_before") is not None:
                # The guard starts on the winning model, the public comparison starts before the tournament.
                learning.before = holder["tournament_before"]
                from samcloud.assistant.review_learning import check_rows

                learning.failing = check_rows(learning.before)
            learning.finish(report)
        except Exception as error:  # noqa: BLE001 - learning never changes the outcome of a review
            LOGGER.warning(
                "assistant review: learning step failed (%s)", type(error).__name__
            )
    if learning is not None and getattr(learning, "attempts", None) is not None:  # Attempts per target
        report.attempts = learning.attempts.report()
    _visual_after(holder.get("visual"), report, log)
    if holder.get("photo_phase") is not None:  # The guard rows of the candidates after its end rules
        link_photo_phase(holder["photo_phase"], getattr(learning, "guard", None))
        report.photo_phase = holder["photo_phase"].report()
    if holder.get("earlier") is not None:
        _join_earlier(report, holder["earlier"])
    from samcloud.assistant.review_checklist import completion_rows

    report.checklist = completion_rows(report, getattr(learning, "after", None), holder.get("claims", {}),
                                       getattr(learning, "_domain", None))
    _edit_stats(project, str(scope), str(kind), report)
    _k8_after(learning, project, str(scope), report, log)
    report.seconds = _now() - started
    report.elements_unchecked = max(0, report.elements_total - report.elements_checked)
    try:
        plan = (
            last_gpu_plan(project, str(scope)) if report.provider == "ollama" else None
        )
        if isinstance(plan, dict):
            report.ollama_context = dict(plan)
    except Exception:  # noqa: BLE001 - informative only
        pass
    if not report.summary:
        if report.status == "incomplete":
            report.summary = _text(
                "incomplete",
                checked=report.elements_checked,
                total=report.elements_total,
                reason=report.reason or "-",
            )
        else:
            report.summary = _text(
                "done",
                checked=report.elements_checked,
                total=report.elements_total,
                applied=report.applied_edits,
                rejected=report.rejected_edits,
            )
    _write_report(project, report)
    log(
        f"{report.status}: {report.summary} {report.reason}".strip()
        + f" | tokens in {report.input_tokens} out {report.output_tokens} cache r/w {report.cache_read_tokens}/"
        f"{report.cache_write_tokens} | cost {report.cost_usd if report.cost_usd is not None else '-'} | "
        f"{report.seconds:.0f} s"
        + (f" (+ {report.limit_wait_seconds:.0f} s waiting for the usage limit)" if report.limit_wait_seconds else "")
        + (f" | stalls {report.stall_count}" if report.stall_count else "")
    )
    return report


def _k8_after(learning: Any, project: Path, scope: str, report: ReviewReport, log: Callable[[str], None]) -> None:
    """The rejection table of this run (by reason), the sheets written and the tool counters."""
    try:
        from samcloud.assistant.rejections import analyze

        report.rejections = analyze(report=report.to_dict())
        if report.rejections.get("rows"):
            log("rejections by reason: " + ", ".join(f"{row['category']} {row['count']}"
                                                      for row in report.rejections["rows"]))
        if report.rejections.get("diagnostics"):
            log(", ".join(f"{row['title']}: {row['count']}" for row in report.rejections["diagnostics"]))
    except Exception as error:  # noqa: BLE001 - informative only
        LOGGER.info("assistant review: rejection table not built (%s)", type(error).__name__)
    try:
        from samcloud.assistant.review_sheets import budget_for

        budget = budget_for(project, scope)
        if budget is not None and budget.written:
            report.sheets = budget.report()
            log(f"comparison sheets: {len(budget.written)} written to {budget.folder}")
    except Exception as error:  # noqa: BLE001
        LOGGER.info("assistant review: sheet report unavailable (%s)", type(error).__name__)
    if learning is not None:
        try:
            report.k8_tools = dict(learning.k8_report())
        except Exception:  # noqa: BLE001
            pass


def _edit_stats(project: Path, scope: str, kind: str, report: ReviewReport) -> None:
    """``applied_batches`` / ``applied_ops`` / ``edits_by_evidence`` of the history edits the review left applied
    (after the score guard).  Never raises."""
    if not report.edit_ids:
        return
    try:
        from samcloud.assistant.edit_evidence import record_stats
        from samcloud.assistant.history import History

        history = History.load(project, scope, _domain(project, scope, kind).history_backend())
        records = []
        for edit_id in report.edit_ids:
            try:
                record = history.edit(edit_id)
            except Exception:  # noqa: BLE001 - an id the history no longer knows
                continue
            if record.get("status") == "active":
                records.append(record)
        stats = record_stats(records)
        report.applied_batches = int(stats["applied_batches"])
        report.applied_ops = int(stats["applied_ops"])
        report.edits_by_evidence = dict(stats["edits_by_evidence"])
        report.edits_photo_verified = int(stats["edits_photo_verified"])
    except Exception as error:  # noqa: BLE001 - the report stands without the counters
        LOGGER.info("assistant review: edit counters unavailable (%s)", type(error).__name__)


def _missing_furniture(learning: Any) -> list[dict[str, Any]]:
    """The SAM3 furniture instances without a plan element (scorecard check ``indoor.missing_furniture``) as the work
    list of the inventory turn; the guard's current scorecard, else the one before the review."""
    guard = getattr(learning, "guard", None)
    card = getattr(guard, "current", None) if guard is not None else None
    if card is None:
        card = getattr(learning, "before", None)
    try:
        from samcloud.assistant.prompts_review import missing_furniture_items

        return missing_furniture_items(card)
    except Exception:  # noqa: BLE001 - no work list
        return []


def _start_photo_phase(project: Path, scope: str, domain: Any, cloud: Any, missing: list[dict[str, Any]],
                       learning: Any, settings: Any, log: Callable[[str], None]) -> Any:
    """The system-led photo phase (:mod:`samcloud.assistant.photo_phase`) with its candidates measured, or None.
    The measurements are system calls of SAMcloud, not tool calls of the model: no turn budget is touched."""
    from types import SimpleNamespace

    from samcloud.assistant.photo_phase import PhotoPhase
    from samcloud.assistant.review_depth import status_text
    from samcloud.assistant.review_tools_photo import photo_evidence_for

    if str(getattr(domain, "kind", "") or "") == "outdoor":  # The outdoor candidates come from the photo offsets
        return _start_outdoor_photo_phase(project, scope, domain, cloud, learning, settings, log)
    try:
        plan = domain.load_base()
        ctx = SimpleNamespace(proposal=SimpleNamespace(plan=plan), project=project, level_id=scope, domain=domain,
                              cloud_or_none=lambda: cloud)

        def wall_thin(model: Any, wall_id: str) -> bool | None:
            if cloud is None:
                return None
            from samcloud.assistant.cloud_quality import element_quality

            row = element_quality(cloud, model, wall_id)
            return None if not row else bool(row.get("thin"))

        def apply_trial(model: Any, op: dict[str, Any]) -> tuple[Any, list[str]]:
            proposal = domain.new_proposal(model)
            changes = proposal.apply(copy.deepcopy(op), cloud=cloud)
            return proposal.plan, [str(change.element_id) for change in changes if change.change == "added"]

        guard = getattr(learning, "guard", None)
        depth = getattr(guard, "depth", None)
        if depth is None:
            from samcloud.assistant.review_depth import judge_for

            depth = judge_for(project, scope, "indoor", settings)
        phase = PhotoPhase(plan, measure=lambda arguments: photo_evidence_for(ctx, arguments), wall_thin=wall_thin,
                           realism=getattr(guard, "realism", None), apply_trial=apply_trial, settings=settings,
                           depth=depth)
        proposed = phase.build(missing)
    except Exception as error:  # noqa: BLE001 - the review goes on without the phase
        LOGGER.warning("assistant review: photo phase unavailable (%s)", type(error).__name__)
        return None
    calls = phase.system_calls
    log(f"photo phase: {len(proposed)} candidates ({len(phase.candidates)} measured, {len(phase.skipped)} without "
        f"photo evidence), system calls {calls['photo_evidence']} photo measurements + {calls['image_check']} image "
        f"checks + {calls.get('depth_check', 0)} depth checks (outside the tool budget); "
        + status_text(depth.status))
    return phase


def outdoor_photo_offsets(project: Path, scope: str, scene: Any) -> dict[str, dict[str, Any]]:
    """``{element id: {"depth_offset", "edge_offset"}}`` of the site scene's photo realism (the in-memory state of
    the review, else the stored measurement of exactly this scene; {} without one)."""
    from samcloud.assistant.visual import realism

    measured = realism.realism_for(project, str(scope), "outdoor", scene)
    if measured is None:
        return {}
    return {str(key): {"depth_offset": None if row.depth_offset is None else row.depth_offset.to_dict(),
                       "edge_offset": None if row.edge_offset is None else row.edge_offset.to_dict(),
                       "type": row.type}
            for key, row in measured.elements.items()}


def _start_outdoor_photo_phase(project: Path, scope: str, domain: Any, cloud: Any, learning: Any, settings: Any,
                               log: Callable[[str], None]) -> Any:
    """The system-led photo phase of the outdoor review (:class:`~samcloud.assistant.photo_phase.OutdoorPhotoPhase`)
    with its candidates measured before / after, or None."""
    from samcloud.assistant.photo_phase import OutdoorPhotoPhase
    from samcloud.assistant.review_depth import judge_for, status_text

    try:
        scene = domain.load_base()

        def apply_trial(model: Any, op: dict[str, Any]) -> tuple[Any, list[str]]:
            proposal = domain.new_proposal(model)
            changes = proposal.apply(copy.deepcopy(op), cloud=cloud)
            return proposal.plan, [str(change.element_id) for change in changes if change.change == "added"]

        guard = getattr(learning, "guard", None)
        depth = getattr(guard, "depth", None) or judge_for(project, scope, "outdoor", settings)
        phase = OutdoorPhotoPhase(scene, offsets=lambda model: outdoor_photo_offsets(project, scope, model),
                                  realism=getattr(guard, "realism", None), apply_trial=apply_trial, settings=settings,
                                  depth=depth)
        proposed = phase.build()
    except Exception as error:  # noqa: BLE001 - the review goes on without the phase
        LOGGER.warning("assistant review: outdoor photo phase unavailable (%s)", type(error).__name__)
        return None
    calls = phase.system_calls
    log(f"photo phase (outdoor): {len(proposed)} candidates ({len(phase.candidates)} measured, {len(phase.skipped)} "
        f"without an improving edit), system calls {calls['image_check']} image checks + {calls.get('depth_check', 0)} "
        "depth checks (outside the tool budget); " + status_text(depth.status))
    return phase


def link_photo_phase(phase: Any, guard: Any) -> None:
    """The score guard's ledger row of every applied photo candidate (accepted / vetoed with the check ...)."""
    rows = list(getattr(guard, "photo_rows", None) or [])
    for candidate in getattr(phase, "candidates", None) or []:
        label = f"photo candidate {candidate.cid}"
        row = next((item for item in reversed(rows) if item.get("label") == label), None)
        if row is not None:
            candidate.guard = {key: row.get(key) for key in ("element", "result", "check", "why", "taken_back")}


def _visual_after(visual: Any, report: ReviewReport, log: Callable[[str], None]) -> None:
    """Realism after the review (after the score guard's end rules) and the todo items the review fixed."""
    if not visual:
        return
    try:
        from samcloud.assistant import review_visual

        state, domain = visual
        with review_visual.LOCK:
            result = state.update(domain.load_base())
        if result is not None and result.score is not None:
            report.realism_photo_after = round(float(result.score), 2)
        from samcloud.assistant import photo_compare

        summary_started = _now()
        with review_visual.LOCK:
            report.photo_agreement_after = photo_compare.agreement_summary(state, limit=0).get("agreement")
            photo_compare.write_summary(state, report.scope)  # per-element agreement for the processing protocol
        report.prestep_seconds["photo_agreement_summary"] = round(_now() - summary_started, 1)
        changed = {
            entry["id"]
            for entry in report.elements
            if entry.get("action") in ("geometry_fixed", "type_changed", "deleted")
        }
        report.todo_fixed = sum(1 for item in report.todo if item.get("id") in changed)
        log(
            f"visual flow: photo realism {report.realism_photo_before} -> {report.realism_photo_after}, "
            f"photo agreement {report.photo_agreement_before} -> {report.photo_agreement_after}, "
            f"{report.overlay_images} overlay photos sent, {report.todo_items} todo items ({report.todo_fixed} fixed), "
            f"{report.check_loop_rollbacks} edits taken back by the check loop"
        )
    except Exception as error:  # noqa: BLE001 - informative only
        LOGGER.info("assistant review: realism after unavailable (%s)", type(error).__name__)


def _review(
    project: Path,
    scope: str,
    kind: str,
    settings: Any,
    creds: dict[str, Any] | None,
    report: ReviewReport,
    log: Callable[[str], None],
    progress: Callable[[float, str], None] | None,
    started: float,
    holder: dict[str, Any] | None = None,
) -> None:
    from datetime import datetime

    from samcloud.assistant import limit_wait, prompts
    from samcloud.assistant.agent import LEAN_REVIEW_WINDOW, run_turn, turn_tools
    from samcloud.assistant.review_learning import ReviewLearning
    from samcloud.assistant.costs import CostLedger
    from samcloud.assistant.domains.base import TIER_FULL
    from samcloud.assistant.history import History, HistoryError
    from samcloud.assistant.providers.base import ProviderError, get_provider
    from samcloud.assistant.settings import effective_model

    last_fraction = [0.0]

    def step(fraction: float, text: str) -> None:
        last_fraction[0] = max(0.0, min(1.0, fraction))
        if progress is not None:
            try:
                progress(max(0.0, min(1.0, fraction)), text)
            except Exception:  # noqa: BLE001 - progress is cosmetic
                pass

    active, reason = review_settings_active(settings, creds)
    settings, creds = _load(settings, creds)
    report.provider = str(getattr(settings, "provider", "") or "")
    if not active:
        report.status, report.reason = "skipped", reason
        return
    model = effective_model(settings, creds, network=True)
    report.model = model
    log(f"provider={report.provider}, model={model}")
    if report.provider == "anthropic":
        from samcloud.app.i18n import t
        from samcloud.assistant.costs import price_for

        if price_for(model, settings) is None:
            log(t("assistant.model_picker.unknown_cost"))
    if not model:
        report.status, report.reason = "failed", _text("no_model")
        return
    stall_s = max(1.0, float(getattr(settings, "review_stall_s", STALL_S) or STALL_S))
    qa_keepalive_s = max(
        0.0,
        float(
            getattr(settings, "review_qa_stall_s", QA_KEEPALIVE_S) or QA_KEEPALIVE_S
        ),
    )
    timeout, deadline = 0.0, float("inf")  # set from the number of objects below
    token_budget = max(0, int(getattr(settings, "review_token_budget", 0) or 0))
    from samcloud.assistant.settings import photos_wanted

    # photos unless the user switched them off (review photos / text only); the model capability is checked below
    photos = photos_wanted(settings, "review_photos")
    try:
        provider = get_provider(report.provider, settings, creds)
    except (ProviderError, ValueError) as error:
        report.status, report.reason = "failed", str(error)
        return
    if report.provider == "claude_code":  # an automatic run never goes on with paid extra usage
        provider.allow_extra_usage = False
    report.cost_kind = {
        "ollama": "local",
        "claude_code": "subscription_equivalent",
    }.get(report.provider, "api")
    if report.provider == "other":
        from samcloud.assistant.providers.ollama import is_local_url

        if is_local_url(settings.other_base_url):
            report.cost_kind = "local"
    if report.provider == "ollama":
        try:
            models = provider.list_models()
        except ProviderError as error:
            report.status, report.reason = "failed", str(error)
            return
        free_gb, loaded = _free_vram_gb(), _ollama_loaded(provider)
        model, photos_ok, note = gpu_plan(
            provider,
            model,
            models,
            free_gb,
            loaded,
            num_ctx_min=int(getattr(settings, "ollama_num_ctx_min", 0) or 0) or None,
            reserve_gb=getattr(settings, "ollama_vram_reserve_gb", None),
        )
        if note:
            log(note)
            report.notes.append(note)
        report.model = model
        if (
            not photos_ok
        ):  # not even the smallest context fits: a clear error, never another model
            report.status, report.reason = "failed", note
            return
        context = ollama_context_plan(
            provider, model, models, free_gb, loaded, settings
        )
        if context is not None:
            log(context.describe(model, photos))
            _GPU_PLANS[(str(project), scope)] = {
                **context.to_dict(),
                "model": model,
                "photos": photos,
                "gpu_free_gb": None if free_gb is None else round(free_gb, 2),
                "ollama_loaded": {
                    key: round(value, 2) for key, value in loaded.items()
                },
            }
    domain = _domain(project, scope, kind)
    if domain is None:
        report.status, report.reason = "skipped", _text("no_domain")
        return
    available, why = domain.availability()
    if not available:
        report.status, report.reason = (
            "skipped",
            _text("no_domain") + (f" ({why})" if why else ""),
        )
        return
    if TIER_FULL not in tuple(getattr(domain, "supported_tiers", ())):
        report.status, report.reason = "skipped", _text("no_full")
        return
    turn_settings = _settings_for_review(settings, model, photos)
    try:
        info = provider.model_info(model)
        sees_images = getattr(info, "supports_images", None) is True
        vision = photos and sees_images
    except ProviderError as error:
        report.status, report.reason = "failed", str(error)
        return
    # Existing user settings keep their explicit batch tool limit across providers.
    batch_tool_cap = max(0, int(getattr(settings, "local_max_tool_calls_per_batch", 0) or 0))
    report.photos_enabled = vision
    from samcloud.assistant import review_profiles

    profile = review_profiles.profile_for(settings, report.provider, model)
    full_profile = profile.to_dict()
    full_profile["max_output_tokens"] = max(profile.max_output_tokens, int(getattr(settings, "max_output_tokens", 0) or 0))
    budget = review_budget(provider, info, settings, profile)
    window = budget["context_tokens"]
    applied = review_profiles.apply_to_turn_settings(turn_settings, profile, settings, info)
    applied.update(review_profiles.apply_to_provider(provider, profile))
    applied.update(review_effort=profile.review_effort, parallel_tool_calls=profile.parallel_tool_calls,
                   max_output_tokens=turn_settings.max_output_tokens)
    report.provider_profile = applied
    log(
        "provider profile: "
        + ", ".join(f"{key} {value}" for key, value in applied.items() if key != "provider")
    )
    if not vision:
        note = _text("points_only" if not sees_images else "photos_off", model=model)
        report.notes.append(note)
        log(note)
    report.cloud_unreadable = domain.cloud_unreadable()
    if report.cloud_unreadable:
        note = _text("no_cloud")
        report.notes.append(note)
        log(f"WARNING: {note}")
    ledger = CostLedger(project)
    backend = domain.history_backend()
    base = domain.load_base()
    # every step before the first model call is timed (report.prestep_seconds + one log line), so a hang guard /
    # timeout report shows where the time went
    lap_at = {"t": started}

    def lap(name: str) -> None:
        now = _now()
        report.prestep_seconds[name] = round(now - lap_at["t"], 1)
        lap_at["t"] = now

    lap("setup")
    # expert-script tournament (P3, switch scripts_tournament, default on): every active slot version on a copy, the
    # best result stored as one undoable edit BEFORE the object batches; off = nothing happens here
    from samcloud.assistant.scripts.tournament import attach_to_review, review_hook

    tournament = review_hook(project, scope, kind, domain, base, log=log, report=report)
    if tournament is not None and tournament[0].edit_id:
        base = domain.load_base()
        report.edit_ids.append(tournament[0].edit_id)
        report.applied_edits += tournament[0].applied_changes
        if holder is not None:
            holder["tournament_before"] = tournament[0].v0_card
    lap("tournament")
    # P1e: the photo realism state of this review (created once, cached; None without measurable photos)
    from samcloud.assistant import review_visual

    realism_state = None
    if review_visual.visual_flow_enabled(settings):
        depthless = {"allow_depthless": True} if getattr(settings, "photo_realism_without_depth", False) else {}
        realism_state = review_visual.start_realism(project, scope, kind, base, log, **depthless)
        if realism_state is not None:
            report.visual_flow = True
            if realism_state.state.result is not None and realism_state.state.result.score is not None:
                report.realism_photo_before = round(float(realism_state.state.result.score), 2)
            try:
                from samcloud.assistant import photo_compare

                report.photo_agreement_before = photo_compare.agreement_summary(realism_state, limit=0).get("agreement")
            except Exception:  # noqa: BLE001 - informative only
                pass
            if holder is not None:
                holder["visual"] = (realism_state, domain)
    lap("realism")
    rows = all_rows = _element_rows(domain, base)
    try:
        report.plan_basis = _plan_basis(project, scope, domain)
    except Exception as error:  # noqa: BLE001 - only a later continuation needs it
        LOGGER.info("assistant review: plan basis unknown (%s)", type(error).__name__)
    if holder is not None and holder.get("only_open"):
        earlier = _earlier_review(project, scope, report.plan_basis)
        if earlier is None:
            log("no earlier review of this plan to continue: all elements are checked")
        else:
            holder["earlier"] = earlier
            left = {str(item) for item in earlier["open_elements"]}
            rows = [row for row in all_rows if str(row["id"]) in left]
            log(f"continued: {len(rows)} open elements of the review of {earlier.get('started_at') or '?'}")
            if not rows:
                report.open_elements, report.status = [], "no_changes"
                return
    report.elements_total = len(rows)
    batch_size = budget["batch_size"]
    report.context_tokens, report.batch_size = budget["context_tokens"], batch_size
    batches = make_batches(rows, batch_size, kind)
    # the self-improving part, the same for every provider: quality score before, the goal with the definition of done,
    # the failing checks, the lessons of earlier projects and the helper scripts (sized for the context window)
    lean = 0 < budget["context_tokens"] < LEAN_REVIEW_WINDOW
    learning = ReviewLearning(project, scope, kind, settings, log)
    try:
        # An unchanged tournament already scored this exact model. Reload and measure any stored win.
        baseline = tournament[0].v0_card if tournament is not None and not tournament[0].edit_id else None
        learning.start(domain, base, rows, budget["context_tokens"], _lang(), lean=lean, baseline=baseline)
        from samcloud.assistant.review_budget import adaptive_limits

        settings = copy.copy(settings)
        report.adaptive_limits = adaptive_limits(settings, len(rows), len(getattr(learning, "failing", []) or []))
        for name, value in report.adaptive_limits.items():
            setattr(settings, name, value)
            setattr(turn_settings, name, value)
        if getattr(learning, "guard", None) is not None:
            learning.guard.gate_trials = settings.review_gate_trials
        if bool(getattr(settings, "review_attempts", True)):  # Variants per target (every provider)
            from samcloud.assistant.attempts import Attempts

            learning.attempts = Attempts(domain, settings, guard=getattr(learning, "guard", None),
                                         compact=bool(lean))
        extra_tools = learning.extra_tools(lean=lean)
        if holder is not None:
            holder["learning"] = learning
    except Exception as error:  # noqa: BLE001 - the review runs without score / lessons / scripts
        LOGGER.warning(
            "assistant review: goal / score / lessons unavailable (%s)",
            type(error).__name__,
        )
        learning.goal, extra_tools = "", []
    if not lean:  # Keep the photo and measurement budget in small windows. The tournament itself still runs.
        extra_tools = attach_to_review(tournament, learning, extra_tools)
        from samcloud.assistant import splat_view

        if vision and not splat_view.unavailable(project):
            extra_tools = [*extra_tools, splat_view.tool()]
            log("splat pictures: on")
    try:  # The comparison sheets of this run (products/assistant/<scope>/sheets/, at most review_sheets_max)
        from samcloud.assistant.review_sheets import start_run

        sheet_budget = start_run(project, scope, settings)
    except Exception as error:  # noqa: BLE001 - the review runs without sheets
        LOGGER.info("assistant review: sheets unavailable (%s)", type(error).__name__)
        sheet_budget = None
    report.scale_check = dict(getattr(learning, "scale", None) or {})
    if report.scale_check.get("text"):
        log(str(report.scale_check["text"]))
    report.rules_used = list(getattr(learning, "rules_used", None) or [])
    compact_visual = bool(profile.compact) or lean
    if realism_state is not None and getattr(learning, "guard", None) is not None:
        try:  # check loop: an edit that lowers an element's photo realism is taken back after its batch
            learning.guard.attach_realism(
                review_visual.RealismCheck(
                    realism_state, float(getattr(settings, "review_realism_drop", 0.03) or 0.03)
                ),
                base,
                float(getattr(settings, "review_realism_drop", 0.03) or 0.03),
            )
        except Exception as error:  # noqa: BLE001 - the review runs without the check loop
            LOGGER.info("assistant review: check loop unavailable (%s)", type(error).__name__)
    if getattr(learning, "guard", None) is not None:  # Depth evidence (indoor and outdoor, every provider)
        try:
            from samcloud.assistant.review_depth import judge_for, status_text

            depth_judge = judge_for(project, scope, kind, settings)
            learning.guard.attach_depth(depth_judge)
            report.depth_evidence = learning.guard.depth_report()
            if getattr(learning, "attempts", None) is not None:
                learning.attempts.depth = depth_judge
            log(status_text(depth_judge.status))
        except Exception as error:  # noqa: BLE001 - the review runs without the depth evidence (image check only)
            LOGGER.info("assistant review: depth evidence unavailable (%s)", type(error).__name__)

    # the complete system prompt of the review: shared core + the goal + ONLY the context of this kind (indoor | outdoor)
    def system_for(photos_per_batch: int) -> str:
        return prompts.review_system_extra(
            kind,
            _lang(),
            project_type=_project_type(project, kind),
            storey=_storey_facts(domain, base, kind),
            photos=vision,
            photos_per_batch=photos_per_batch if vision else None,
            goal=learning.goal,
            visual=(
                ("compact" if compact_visual else "full")
                if realism_state is not None
                else ""
            ),
            photo_tools=not lean,
        )

    if vision and profile.images_per_turn:  # the provider profile's image budget of one turn
        budget["photos_per_batch"] = max(
            MIN_PHOTOS_PER_BATCH, min(budget["photos_per_batch"], int(profile.images_per_turn))
        )
    system_extra = system_for(budget["photos_per_batch"])
    max_prompt, too_small = 0, ""
    # the user's notes go into every turn: they count as rules when batches and photos are planned
    notes_text = project_focus.prompt_block(project_focus.load(project)) if report.hints else ""
    if budget[
        "context_tokens"
    ]:  # batch size and photos follow the room the tool loop keeps (the goal block stays whole)
        try:
            plan_tools, _ = turn_tools(
                domain,
                TIER_FULL,
                images_allowed=vision,
                review=True,
                window=budget["context_tokens"],
                extra_tools=extra_tools,
            )
            room = fit_budget_to_room(budget, system_extra + notes_text, plan_tools, turn_settings)
            system_extra = system_for(budget["photos_per_batch"])
            if budget["batch_size"] != batch_size:
                batch_size = report.batch_size = budget["batch_size"]
                batches = make_batches(rows, batch_size, kind)
            max_prompt = (
                room["prompt_budget"]
                - room["system"]
                - room["tools"]
                - MIN_LOOP_ROOM_TOKENS
            )
            if notes_text:  # still split batches when the notes used up the planned room
                max_prompt = max(1, max_prompt)
            one = PROMPT_TOKENS_BATCH + PROMPT_TOKENS_PER_OBJECT
            loop_need = (PHOTO_TOKENS if vision else 0) + MIN_TOOL_ROOM_TOKENS
            left = room["prompt_budget"] - room["system"] - room["tools"] - one
            if (
                left + len(notes_text) // 3 < loop_need  # the notes alone never fail a run: the turn shortens
            ):  # not even one object with one photo fits: a clear message instead of an overflow
                from samcloud.assistant.agent import CONTEXT_BUDGET_RATIO

                minimum = (
                    int(
                        math.ceil(
                            (room["system"] + room["tools"] + one + loop_need)
                            / CONTEXT_BUDGET_RATIO
                            / 8192.0
                        )
                    )
                    * 8192
                )
                too_small = _text(
                    "window_small",
                    model=model,
                    window=room["window"],
                    system=room["system"],
                    tools=room["tools"],
                    prompt=one,
                    room=left,
                    need=loop_need,
                    minimum=minimum,
                )
            log(
                f"context budget: window {room['window']}, prompt budget {room['prompt_budget']} tokens = rules + goal "
                f"~{room['system']}, tools ~{room['tools']}"
                + (
                    f" (descriptions shortened, level {room['tool_level']})"
                    if room["tool_level"]
                    else ""
                )
                + f", batch question ~{room['prompt']}, room for tool results and photos ~{room['room']}; "
                f"answer up to {room['max_output']}"
            )
        except Exception as error:  # noqa: BLE001 - the review runs with the window-based budget
            LOGGER.info(
                "assistant review: context room not planned (%s)", type(error).__name__
            )
    effective = profile.to_dict()
    changes = {key: value for key, value in effective.items() if value != full_profile[key]}
    largest_batch = max(getattr(settings, "review_batch_size", 6), getattr(settings, "review_batch_size_max", 0))
    if budget["batch_size"] < largest_batch:
        changes["batch_size"] = budget["batch_size"]
    if vision and budget["photos_per_batch"] < min(MAX_PHOTOS_PER_BATCH, full_profile["images_per_turn"]):
        changes["photos_per_batch"] = budget["photos_per_batch"]
    if changes:
        detail = ", ".join(f"{key}={value}" for key, value in changes.items())
        message = f"reduced for context window {window} tokens: {detail}"
        report.profile_reductions.append(f"[AI review] {message}")
        log(message)
    if too_small:
        log(too_small)
        report.status, report.reason = "failed", too_small
        return
    rooms = _room_index(base, kind)
    # Buildings, rebuild candidates and elements with hard / large defects first, small items last
    shell_texts: dict[str, list[str]] = {}
    if kind == "indoor":
        from samcloud.assistant import shell_findings

        found = shell_findings.measure(base)
        shell_texts = shell_findings.by_element(found)
        if found:
            log(f"shell check: {len(found)} finding(s), their elements come first")
    priority = None
    if bool(getattr(settings, "review_priority", True)):
        try:
            from samcloud.assistant.review_priority import Priority

            priority = Priority.build(domain, base, rows, kind, getattr(learning, "failing", None) or [],
                                      project=project, shell=shell_texts)
            priority.focus_types = project_focus.element_types(project_focus.load(project))
            batches = priority.order(rows, batch_size, make_batches, kind)
            log(priority.describe())
        except Exception as error:  # noqa: BLE001 - the review keeps the type order
            LOGGER.info("assistant review: priority order unavailable (%s)", type(error).__name__)
            priority = None
    # loop guard by the number of objects and of batches (every type has its own batches) + retries + the final turn
    max_turns = max(math.ceil(len(rows) / batch_size), len(batches)) * 2 + 2
    timeout, limit_text = time_limit(settings, len(rows), report.provider, defects=len(getattr(learning, "failing", []) or []))
    deadline = started + timeout
    report.time_limit_s = round(timeout, 1)
    log(limit_text)
    log(
        f"{len(rows)} elements in {len(batches)} batches of up to {batch_size}, {report.provider} / {model}, {kind} "
        f"context, context window {budget['context_tokens'] or '?'} tokens, photos "
        f"{'on (about ' + str(budget['photos_per_batch']) + ' per batch)' if vision else 'off'}, stall guard {stall_s:.0f} s"
        + (f", token budget {token_budget}" if token_budget else "")
    )
    lap("planning")
    # privacy masks (measured photos, bounded) + object dossiers (point cloud + photos -> model -> DXF / IFC), both
    # before the first turn; one privacy session keeps SAM loaded for both and is released before the model turns
    if vision:
        from samcloud.assistant.visual.privacy_masks import privacy_session

        privacy_scope = privacy_session()
    else:
        privacy_scope = contextlib.nullcontext()
    splat_images: dict[str, list[tuple[str, bytes]]] = {}
    with privacy_scope as privacy:
        if vision:
            report.privacy = _prepare_privacy(project, settings, realism_state, log, report)
        lap("privacy_masks")
        dossier_texts, clusters = _prepare_dossiers(
            project,
            scope,
            kind,
            domain,
            base,
            settings,
            timeout,
            vision,
            log,
            report,
            getattr(learning, "before", None),
            session=privacy,
            splat_images=splat_images,
        )
        lap("dossiers")
    # Automatic TRELLIS shape probes of the worst furniture (deviation QA); their evidence joins the dossier lines
    shape_probes = int(getattr(settings, "review_shape_probes", 6) or 0)
    if kind == "indoor" and shape_probes > 0 and getattr(base, "furniture", None):
        from samcloud.bim.furniture_helper.auto import auto_probe

        probed = auto_probe(project, base, str(scope), max_items=shape_probes,
                            seconds=min(900.0, 0.15 * timeout), log=log,
                            min_coverage=float(getattr(settings, "review_shape_probe_min_coverage", 0.30)))
        dossier_texts = dict(dossier_texts or {})
        for element_id, text in probed["texts"].items():
            dossier_texts[element_id] = (dossier_texts.get(element_id, "") + " | " + text).lstrip(" |")
        report.notes.append(f"shape probes: {len(probed['results'])} run"
                            + (f" ({', '.join(probed['results'])})" if probed["results"] else "")
                            + (f", {probed['error']}" if probed.get("error") else ""))
        report.shape_probes = sorted(probed["results"])
        lap("shape_probes")
    report.prestep_seconds["total"] = round(_now() - started, 1)
    log(
        "pre-steps before the first model call: "
        + ", ".join(f"{key} {value:.1f} s" for key, value in report.prestep_seconds.items())
    )
    type_before = {
        str(row["id"]): (
            str(row.get("type") or "")
            + (f":{row.get('label')}" if row.get("type") == "furniture" else "")
        )
        for row in all_rows
    }
    entries: dict[str, dict[str, Any]] = {}
    cloud = None
    fatal: str | None = None
    fatal_kind = ""
    stop_reason = ""
    if float(getattr(settings, "review_timeout_s", 0) or 0) > 0:
        final_reserve = timeout * FINAL_TURN_SHARE
    else:
        final = float(getattr(settings, "review_final_turn_s", FINAL_TURN_S) or 0)
        final_reserve = min(FINAL_TURN_S if final <= 0 else final, timeout * 0.5)

    def record_result(result: Any, batch_ids: list[str], prompt_text: str) -> None:
        nonlocal cloud
        report.turns += 1
        _usage_add(report, result)
        if result.cloud is not None:
            cloud = result.cloud
        photo_calls = sum(
            1
            for item in result.tool_log
            if base_name(item.get("tool")) in ("element_photos", "photos_at", "splat_view") and item.get("ok")
        )
        stats = dict(getattr(result, "tool_stats", None) or {})
        report.photo_calls += photo_calls
        report.photos_used += int(
            stats.get("images", photo_calls) or 0
        )  # pictures the model really got
        report.overlay_images += int(stats.get("overlay_images", 0) or 0)
        report.tool_calls += len(result.tool_log)
        for item in result.tool_log:
            name = base_name(item.get("tool"))
            report.tool_counts[name] = report.tool_counts.get(name, 0) + 1
            if not item.get("ok"):
                report.tool_errors += 1
                key = item.get("error_key") or "unknown"
                errors = report.tool_error_details.setdefault(name, {})
                detail = errors.setdefault(key, {"count": 0, "examples": []})
                detail["count"] += 1
                args = str(item.get("args") or "")[:160]
                if args and len(detail["examples"]) < 3 and args not in detail["examples"]:
                    detail["examples"].append(args)
        report.tool_budget = merge_budget(report.tool_budget, getattr(result, "tool_budget", None) or None)
        reasons = dict(getattr(result, "edit_reasons", None) or {})
        report.rejected_edits += int(result.rejected_changes or 0)
        if int(result.rejected_changes or 0) > 0:  # Why the QA dropped edits of this turn (log + report)
            findings = list(getattr(result, "rejected_findings", None) or [])
            from samcloud.assistant.rejections import qa_feedback

            rows = qa_feedback(findings, limit=4)
            entry = {"label": str(report.turns), "turn": report.turns,
                     "rejected": int(result.rejected_changes or 0),
                     "whole_turn": not bool(result.summary),
                     "findings": [f"{row['check']} {row['subject']}".strip() for row in rows],
                     "what_would_pass": [row["what_would_pass"] for row in rows][:2]}
            report.rejection_log.append(entry)
            log("QA rejected " + str(entry["rejected"]) + " changes of turn " + str(report.turns)
                + (" (whole turn)" if entry["whole_turn"] else " (salvage drops)") + ": "
                + ("; ".join(entry["findings"]) or "no finding recorded"))
        verdicts = {row["id"]: row for row in prompts.parse_review_line(result.reply)}
        report.suggestions.extend(
            item
            for item in prompts.parse_review_suggestions(result.reply)
            if item not in report.suggestions
        )
        _add_hint_answers(report, prompts.parse_review_notes(result.reply))
        if report.hints and result.error is None:  # which notes this request really carried
            report.hint_turns += 1
            for number in result.notes_missing:
                if number <= len(report.hints):
                    report.hints_missed[str(number)] = report.hints_missed.get(str(number), 0) + 1
        cut = "project notes shortened in some turns: the context window is too small"
        if result.notes_cut and cut not in report.notes:
            report.notes.append(cut)
            log(cut)
        actions: dict[str, tuple[str, str | None]] = {}
        change_notes: dict[str, str] = {}
        stored = False
        if (
            result.error is None
            and result.proposal is not None
            and result.summary
            and (result.qa is None or result.qa.ok)
        ):
            try:
                accepted = History.load(project, scope, backend).accept_with_report(
                    result.proposal,
                    prompt=prompt_text[:2000],
                    provider=report.provider,
                    model=report.model,
                    source=REPORT_SOURCE,
                )
                stored = True
                report.edit_ids.append(accepted.edit_id)
                report.applied_edits += len(result.summary)
                actions = _actions(result.proposal)
                for change in getattr(result.proposal, "changes", []) or []:
                    note = str(getattr(change, "note", "") or "")
                    if note:
                        change_notes.setdefault(
                            str(getattr(change, "element_id", "")), note
                        )
            except HistoryError as error:
                report.rejected_edits += len(result.summary)
                report.history_rejected_edits += len(result.summary)
                report.notes.append(f"history: {error.key}")
        learning.note_turn(
            result, stored
        )  # lessons of the answer; QA outcome of the edits the scripts proposed
        for element_id in set(batch_ids) | set(actions) | set(verdicts):
            entry = entries.setdefault(
                element_id,
                {
                    "id": element_id,
                    "type_before": type_before.get(element_id, ""),
                    "type_after": type_before.get(element_id, ""),
                    "action": "checked",
                    "reason": "",
                },
            )
            if element_id in actions:
                action, new_type = actions[element_id]
                entry["action"] = action
                if action == "type_changed" and new_type:
                    entry["type_after"] = new_type
                elif action == "deleted":
                    entry["type_after"] = ""
                elif action == "added":
                    entry["type_before"] = ""
                    entry["type_after"] = new_type or entry["type_after"]
            elif (
                element_id in verdicts
                and verdicts[element_id]["verdict"] == "doubtful"
                and entry["action"] == "checked"
            ):
                entry["action"] = "doubtful"
            if element_id in verdicts and verdicts[element_id]["reason"]:
                entry["reason"] = verdicts[element_id]["reason"]
            elif element_id in actions and reasons.get(element_id):
                entry["reason"] = reasons[element_id][
                    :200
                ]  # the reason given with the edit call
            elif (
                element_id in actions
                and not entry["reason"]
                and change_notes.get(element_id)
            ):
                entry["reason"] = change_notes[element_id][
                    :200
                ]  # a follow-up change (e.g. a room cut by a wall edit)

    answered = False

    def wait_for_limit(value: Any) -> bool:
        """True when the used-up limit of the subscription was waited for (:func:`_now` stands still)."""
        result = limit_wait.wait(project, getattr(value, "limit_reset", None), scope=scope, log=log,
                                 tick=lambda text: step(last_fraction[0], text))
        if result is None:
            return False
        report.limit_wait_seconds += result.seconds
        report.limit_waits.append({"resets_at": datetime.fromtimestamp(result.resets_at).astimezone().isoformat(timespec="minutes"),
                                   "seconds": round(result.seconds, 1), "outcome": result.outcome})
        if result.resumed:
            _usage_add(report, value)  # what the unanswered turn used
        elif result.outcome == "stopped":
            value.error = f"{_text('wait_stopped')}: {value.error}"
        return result.resumed

    def ask(*args: Any, **kwargs: Any) -> tuple[bool, Any]:
        """:func:`ask_once`; when the subscription's limit is used up, the same turn again after its reset."""
        while True:
            finished, value = ask_once(*args, **kwargs)
            if not finished or getattr(value, "error_kind", None) != "rate_limited" or not wait_for_limit(value):
                return finished, value

    def ask_once(
        prompt_text: str,
        selection: list[dict[str, Any]],
        tool_calls: int = MAX_TOOL_CALLS_PER_BATCH,
        label: str = "",
        session: Any = None,
        images: list[bytes] | None = None,
    ) -> tuple[bool, Any]:
        """Run one logical turn, retrying a lost connection only after this review already got an answer.

        ``run_turn`` only prepares a proposal; the caller applies it through ``record_result`` after this function
        returns. Retrying here therefore sends the identical prompt without applying an edit twice.  On a stall the
        heartbeat's phase / tool / args are recorded in the report and the association by ``label`` names the batch.
        """
        nonlocal answered
        heartbeat: dict[str, Any] = {
            "t": _now(),
            "phase": "model",
            "tool": "",
            "args_summary": "",
        }
        previous: Any = None
        for retry, delay in enumerate((0.0, *CONNECTION_RETRY_DELAYS_S)):
            if retry:
                detail = str(getattr(previous, "error", "") or "")[:200]
                message = (
                    f"[AI review] connection lost, retry {retry}/{len(CONNECTION_RETRY_DELAYS_S)} "
                    f"in {delay:g} s: {detail}"
                )
                LOGGER.info("%s", message)
                log(message)
                time.sleep(delay)
            remaining = deadline - _now()
            turn_settings.max_tool_calls = int(tool_calls)
            # A turn after a turn whose edits raised the score gets more edit / photo calls (within the hard cap)
            guard = getattr(learning, "guard", None)
            progress_made = bool(guard is not None and callable(getattr(guard, "last_turn_progress", None))
                                 and guard.last_turn_progress())
            turn_settings.review_budget_bonus = (
                int(getattr(settings, "review_budget_bonus_calls", BONUS_CALLS) or 0) if progress_made else 0
            )
            request = max(profile.request_timeout_s, float(getattr(settings, "request_timeout_s", 120) or 120))
            turn_settings.request_timeout_s = max(
                10.0, min(request, stall_s, remaining)
            )
            turn_settings.agent_timeout_s = max(
                10.0, min(stall_s * AGENT_SESSION_FACTOR, remaining)
            )
            heartbeat["t"] = _now()
            heartbeat["phase"] = "model"
            heartbeat["tool"] = ""
            heartbeat["args_summary"] = ""
            for flag in ("stall_detected", "stalled_for", "deadline_hit"):
                heartbeat.pop(flag, None)
            # a turn the stall guard gives up can make no further request (its thread is abandoned, never applied)
            turn_provider = _DeadlineProvider(
                provider, deadline, heartbeat, qa_keepalive_s=qa_keepalive_s
            )
            turn_domain = _keepalive_domain(domain, turn_provider)
            finished, value = _run_watched(
                lambda: run_turn(
                    project=project,
                    level_id=scope,
                    prompt=prompt_text,
                    selection=selection,
                    settings=turn_settings,
                    creds=creds,
                    provider=turn_provider,
                    ledger=ledger,
                    cloud=cloud,
                    domain=turn_domain,
                    tier=TIER_FULL,
                    system_extra=system_extra,
                    review=True,
                    extra_tools=extra_tools,
                    session=session,
                    images=images,
                ),
                heartbeat,
                stall_s,
                deadline,
                cancel=turn_provider.cancel,
                on_alive=lambda beat, _label=label: step(
                    last_fraction[0],
                    f"batch {_label or '?'}: working ({beat.get('phase', 'model')}"
                    f"{', tool ' + str(beat['tool']) if beat.get('tool') else ''})",
                ),
            )
            if not finished:
                turn_provider.abandoned = True
                if heartbeat.get("stall_detected"):
                    stall = {
                        "batch": label or "?",
                        "phase": heartbeat.get("phase", "model"),
                        "tool": heartbeat.get("tool", ""),
                        "args_summary": heartbeat.get("args_summary", ""),
                        "seconds": round(
                            float(heartbeat.get("stalled_for", stall_s)), 1
                        ),
                    }
                    report.stalls.append(stall)
                    report.stall_count += 1
                    message = (
                        f"batch {stall['batch']}: stalled after {stall['seconds']:.0f} s in phase "
                        f"{stall['phase']}"
                    )
                    if stall["tool"]:
                        message += f" (tool {stall['tool']} {stall['args_summary']})"
                    log(message)
                return finished, value
            if getattr(value, "error_kind", None) != "unreachable":
                if getattr(value, "error", None) is None:
                    answered = True
                return finished, value
            if not answered or retry == len(CONNECTION_RETRY_DELAYS_S):
                return finished, value
            previous = value
        return True, previous  # pragma: no cover - the loop always returns

    def batch_calls(live: list[dict[str, Any]]) -> int:
        count = min(len(live), batch_size) if lean_plan.lean else len(live)
        defects = sum(bool(priority and priority.tier_of(str(row["id"])) <= 1) or str(row.get("type")).split(":", 1)[0] == "stair" for row in live)
        calls = tool_call_limit(count, defects=defects)
        return min(calls, batch_tool_cap) if batch_tool_cap else calls

    def batch_prompt(live: list[dict[str, Any]], current: Any, index: int) -> str:
        fits = _fits(domain, current, [str(row["id"]) for row in live], cloud, kind)
        payload = _batch_payload(live, fits)
        for item in payload:  # the compact dossier line of every object (object_dossier shows the pictures)
            text = dossier_texts.get(str(item.get("id")))
            if text:
                item["dossier"] = text
            if shell_texts.get(str(item.get("id"))):
                item["shell"] = shell_texts[str(item["id"])][:3]
            if realism_state is not None:  # P1e: photo realism + signed corrections with consensus
                row = review_visual.realism_row(
                    realism_state, str(item.get("id")), compact=compact_visual
                )
                if row is not None:
                    item["realism"] = row
        batch_context = _batch_context(
            payload, _room_index(current, kind) if rooms else []
        )
        batch_tool_calls = batch_calls(live)
        if batch_tool_cap:
            batch_context["local_tool_calls_per_object"] = max(
                1, batch_tool_calls // len(live)
            )
        batch_context["tool_calls"] = batch_tool_calls
        if vision:
            batch_context["photos"] = (min(budget["photos_per_batch"], lean_plan.photos) if lean_plan.lean
                                       else budget["photos_per_batch"])
        if lean_plan.lean:  # Time runs short: lean batch (fewer photos, the dossier text as the overview)
            batch_context["lean"] = {"photos": lean_plan.photos if vision else 0,
                                     "tool_calls_per_object": max(1, batch_tool_calls // max(1, len(live)))}
        if todo:
            live_ids = {str(row["id"]) for row in live}
            batch_context["todo"] = [
                {"id": item["id"], "issue": item["issue"]}
                for item in todo
                if item["id"] in live_ids
            ]
            batch_context["todo_open"] = sum(
                1
                for item in todo
                if item["id"] not in live_ids and item["id"] not in checked
            )
        score_hint = learning.batch_hint([str(row["id"]) for row in live])
        if (
            score_hint
        ):  # the failing checks of the quality score that name objects of this batch
            batch_context["hint"] = score_hint
        return prompts.review_batch_prompt(
            payload, index=index, total=len(batches), kind=kind, context=batch_context
        )

    checked: set[str] = set()
    todo: list[dict[str, Any]] = []
    from samcloud.assistant.review_priority import LeanPlanner, coverage_report

    lean_plan = LeanPlanner.from_settings(settings)  # Lean batches when the time runs short

    lean_ids: set[str] = set()
    if (
        realism_state is not None
        and realism_state.state.result is not None
        and realism_state.state.result.hotspots
        and deadline - _now() - final_reserve >= MIN_TURN_S
    ):
        from samcloud.assistant import prompts_review
        from samcloud.assistant.review_tools_visual import scene_overview_enabled

        worst = review_visual.worst_elements(
            realism_state, 8 if compact_visual else 20, compact=compact_visual
        )
        overlays = review_visual.overlay_count_for(
            len(realism_state.state.views),
            float(getattr(settings, "review_overlay_share", 0.1) or 0.1),
        )
        visual_prompt = prompts_review.review_visual_pass_prompt(
            worst,
            kind=kind,
            photos=len(realism_state.state.views),
            overlays=overlays,
            images=vision,
            compact=compact_visual,
            overview=scene_overview_enabled() and not lean,
        )
        step(0.0, "visual pass")
        log(
            f"visual pass: {len(worst)} worst elements listed, about {overlays} overlay photos offered "
            f"({'images' if vision else 'text only'})"
        )
        finished, result = ask(
            visual_prompt, [], tool_calls=8 if not compact_visual else 4, label="visual"
        )
        report.batches += 1
        if finished:
            record_result(result, [], visual_prompt)
            if result.error is not None and result.error_kind in FATAL_KINDS:
                fatal = str(result.error)
                fatal_kind = str(result.error_kind or "")
            known = {str(row["id"]) for row in rows}
            todo = [
                item
                for item in review_visual.parse_todo(result.reply or "")
                if item["id"] in known
            ]
        report.todo = list(todo)
        report.todo_items = len(todo)
        if todo:
            batches[:], seeded = review_visual.seed_batches(
                rows, todo, batch_size, kind, make_batches
            )
            if priority is not None and kind == "outdoor":  # The todo items join the defect tier, buildings first
                try:
                    priority.add_todo([str(item["id"]) for item in todo])
                    batches[:] = priority.order(rows, batch_size, make_batches, kind)
                except Exception as error:  # noqa: BLE001
                    LOGGER.info("assistant review: priority after the visual pass failed (%s)", type(error).__name__)
            max_turns = max(math.ceil(len(rows) / batch_size), len(batches)) * 2 + 3
            log(
                f"visual pass: {len(todo)} todo items, {seeded} elements moved to the first batches: "
                + ", ".join(item["id"] for item in todo[:12])
            )
        else:
            log("visual pass: no todo items (batch order unchanged)")

    splat_limit = min(budget["photos_per_batch"], profile.images_per_call, profile.images_per_turn)
    if vision and splat_images and splat_limit:
        # A prompt is one image call. Keep both views together where the profile permits it.
        split = []
        for batch in batches:
            part, count = [], 0
            for row in batch:
                size = min(splat_limit, len(splat_images.get(str(row["id"]), [])))
                if count + size > splat_limit:
                    split.append(part)
                    part, count = [], 0
                part.append(row)
                count += size
            if part:
                split.append(part)
        batches[:] = split
        max_turns = max(max_turns, 2 * len(batches) + 2)

    def _turn(
        live: list[dict[str, Any]], index: int, label: str
    ) -> tuple[bool, Any, str, list[dict[str, Any]]]:
        """One turn of the given batch objects that are still present; returns what was really sent."""
        current = domain.load_base()
        if realism_state is not None:  # the measured state follows the stored edits (incremental, no-op when same)
            try:
                with review_visual.LOCK:
                    realism_state.update(current)
            except Exception as error:  # noqa: BLE001 - the batch runs with the last measurement
                LOGGER.info(
                    "assistant review: realism update failed (%s)", type(error).__name__
                )
        present = {str(row["id"]) for row in _element_rows(domain, current)}
        for element_id in [str(row["id"]) for row in live]:
            if (
                element_id not in present
            ):  # changed by an earlier batch (deleted / converted)
                checked.add(element_id)
        live = [row for row in live if str(row["id"]) in present]
        if not live:
            return True, None, "", live
        prompt_text = batch_prompt(live, current, index)
        # per-object chunking: a batch whose question would not leave the tool loop its room is split; the rest becomes
        # the next batch (from CHARS_PER_TOKEN, the same estimate as the agent's budget)
        while (
            max_prompt > 0 and len(live) > 1 and len(prompt_text) / 3.0 + 1 > max_prompt
        ):
            keep = max(1, len(live) // 2)
            batches.insert(index, live[keep:])
            log(
                f"batch {index}: {len(live)} objects do not fit the context window, {len(live) - keep} move to the next batch"
            )
            live = live[:keep]
            prompt_text = batch_prompt(live, current, index)
        selection = [
            {"type": "element", "id": str(row["id"]), "kind": _type_key(row)}
            for row in live
        ]
        batch_tool_calls = batch_calls(live)
        images = []
        if vision and splat_images:
            from samcloud.assistant import prompts_review

            hint = prompts_review.splat_hint(_lang())
            limit = min(splat_limit, lean_plan.photos) if lean_plan.lean else splat_limit
            if max_prompt:
                limit = min(limit, max(0, int((max_prompt - len(prompt_text) / 3 - 100 - len(hint) / 3) // 2000)))
            labels = []
            for row in live:
                key = str(row["id"])
                for view, image in splat_images.get(key, [])[:limit - len(images)]:
                    labels.append(f"{key} {view}")
                    images.append(image)
            if images:
                prompt_text += f"\nSplat views in order (target centred): {', '.join(labels)}\n{hint}"
        finished, result = ask(prompt_text, selection, batch_tool_calls, label=label, images=images)
        return finished, result, prompt_text, live

    def _apply(
        result: Any, live: list[dict[str, Any]], prompt_text: str, label: str
    ) -> bool:
        """Record one finished turn; True when a fatal error stops the whole review."""
        nonlocal fatal, fatal_kind
        record_result(result, [str(row["id"]) for row in live], prompt_text)
        if result.error is not None:
            log(f"batch {label}: {result.error_kind}: {str(result.error)[:200]}")
            if result.error_kind == "context":
                report.context_overflows += 1
            if result.error_kind in FATAL_KINDS:
                fatal = str(result.error)
                fatal_kind = str(result.error_kind or "")
                return True
            if result.error_kind != "timeout":
                checked.update(
                    str(row["id"]) for row in live
                )  # looked at, but the turn ended with an error
            return False
        checked.update(str(row["id"]) for row in live)
        log(
            f"batch {label}/{len(batches)}: {len(result.summary)} changes"
            f"{' applied' if result.summary and result.qa is not None and result.qa.ok else ''}, "
            f"{result.rejected_changes} rejected, {len(result.tool_log)} tool calls"
        )
        return False

    index = 0
    while index < len(batches):
        batch = batches[index]
        index += 1
        if fatal is not None:  # the visual pass already ended with a fatal provider error
            break
        if (priority is not None and not lean_plan.lean
                and lean_plan.should_switch(len(batches) - index + 1, deadline - _now() - final_reserve)):
            # The rest does not fit the time left at the measured pace: lean batches instead of none
            rest = [row for part in batches[index - 1:] for row in part if str(row["id"]) not in checked]
            batches[index - 1:] = lean_plan.lean_batches(rest, batch_size, priority, make_batches, kind,
                                                         deadline - _now() - final_reserve)
            lean_plan.switched_at = index
            log(f"time budget: {len(rest)} elements left, pace {lean_plan.pace() or 0:.0f} s per batch -> "
                f"{len(batches) - index + 1} lean batches ({lean_plan.photos} photos, text overview)")
            if index > len(batches):
                break
            batch = batches[index - 1]
        if deadline - _now() - final_reserve < MIN_TURN_S:
            stop_reason = "limit"
            break
        if report.batches >= max_turns:
            stop_reason = _text("turn_cap", turns=max_turns)
            break
        if token_budget and report.total_tokens >= token_budget:
            stop_reason = _text("token_budget", tokens=token_budget)
            break
        step((index - 1) / max(1, len(batches)), f"batch {index}/{len(batches)}")
        batch_started = limit_wait.working_clock()
        finished, result, prompt_text, live = _turn(batch, index, str(index))
        if not live:
            continue
        report.batches += 1
        lean_plan.note_batch(limit_wait.working_clock() - batch_started)
        if lean_plan.lean:
            lean_ids.update(str(row["id"]) for row in live)
        if finished:
            if _apply(result, live, prompt_text, str(index)):
                break
            continue
        # stall guard (or the optional time limit): record the stall, then retry the batch ONCE as two halves
        report.notes.append(f"batch {index} stalled")
        log(f"batch {index}: no answer / tool call, retrying once at half size")
        if deadline - _now() - final_reserve < MIN_TURN_S:
            stop_reason = "limit"
            break
        if len(live) < 2:
            continue
        keep = max(1, len(live) // 2)
        halves = ((live[:keep], f"{index}.1"), (live[keep:], f"{index}.2"))
        stop_outer = False
        for part, label in halves:
            if deadline - _now() - final_reserve < MIN_TURN_S:
                stop_reason = "limit"
                stop_outer = True
                break
            finished, result, prompt_text, live_part = _turn(part, index, label)
            if not live_part:
                continue
            report.batches += 1
            if not finished:
                report.notes.append(f"batch {label} stalled")
                log(f"batch {label}: no answer / tool call, left unchecked")
                continue
            if _apply(result, live_part, prompt_text, label):
                stop_outer = True
                break
        if stop_outer:
            break

    def _photo_phase_apply(phase: Any, model_result: Any) -> None:
        """The candidates the model accepted (and, by default, the unanswered ones) as system turns through the
        same proposal, QA gate, edit history and score guard as every edit of the model."""
        from samcloud.assistant.agent import QA_DIRNAME, TurnResult, _domain_qa
        from samcloud.assistant.edit_evidence import stamp
        from samcloud.assistant.edits import EditError, EditOp
        from samcloud.assistant.paths import assistant_dir
        from samcloud.assistant.photo_phase import handled_by

        evidence_used, targets_used = handled_by(getattr(model_result, "proposal", None))
        still = None
        if getattr(getattr(learning, "guard", None), "current", None) is not None:
            still = [str(item.get("id")) for item in _missing_furniture(learning)]
        todo = phase.settle(str(getattr(model_result, "reply", "") or ""), handled_evidence=evidence_used,
                            handled_targets=targets_used, still_missing=still)
        guard = getattr(learning, "guard", None)
        for candidate in todo:
            if deadline - _now() < MIN_TURN_S / 4:
                candidate.status, candidate.note = "skipped", "time limit of the review"
                continue
            base_now = domain.load_base()
            proposal = domain.new_proposal(base_now)
            try:
                proposal.apply(EditOp.from_dict(candidate.op), cloud=cloud)
            except EditError as error:
                candidate.status, candidate.note = "refused", str(error.message)[:240]
                continue
            except Exception as error:  # noqa: BLE001 - a broken candidate never stops the review
                candidate.status, candidate.note = "refused", f"{type(error).__name__}"
                continue
            target = candidate.op.get("target")
            stamp(proposal.ops, "photo", {str(target): candidate.views} if target else None)
            try:
                qa = _domain_qa(domain, proposal, base_now, assistant_dir(project, scope) / QA_DIRNAME)
            except Exception as error:  # noqa: BLE001 - no QA: not applied
                candidate.status, candidate.note = "refused", f"QA failed ({type(error).__name__})"
                continue
            if not qa.ok:
                candidate.status = "refused"
                candidate.note = ("QA: " + prompts.format_findings(qa.new_findings))[:240]
                report.rejected_edits += len(proposal.summary())
                continue
            result = TurnResult(reply="", proposal=proposal, summary=proposal.summary(), qa=qa,
                                provider=report.provider, model=report.model, cloud=cloud)
            if guard is not None:
                guard.next_label = f"photo candidate {candidate.cid}"
            record_result(result, [], f"PHOTO CANDIDATE {candidate.cid} (measured by SAMcloud): {candidate.line()}"
                          f" - {candidate.note}")
            candidate.status = "applied"
            log(f"photo phase: {candidate.cid} applied as a system turn ({candidate.note})")

    # inventory turn: the point clusters no element explains and the furniture SAM3 found without an element (work
    # list): model them (photos, points or an own script) or say why not
    missing = _missing_furniture(learning) if kind == "indoor" else []
    report.missing_furniture = len(missing)
    # System-led photo phase: SAMcloud measures the photo candidates itself (missing furniture, walls in a thin
    # cloud / with a poor image check) and puts them on top of the inventory turn; the model answers yes / no / adjust
    phase = None
    if (
        photo_phase_enabled(settings, kind, photos)
        and fatal is None
        and not stop_reason
        and deadline - _now() - final_reserve >= MIN_TURN_S
    ):
        step(0.93, "photo candidates")
        phase = _start_photo_phase(project, scope, domain, cloud, missing, learning, settings, log)
    phase_block = phase.prompt_block() if phase is not None else ""
    if (
        (clusters or missing or phase_block)
        and fatal is None
        and not stop_reason
        and deadline - _now() - final_reserve >= MIN_TURN_S
        and (not token_budget or report.total_tokens < token_budget)
    ):
        lean_clusters = 0 < budget["context_tokens"] < LEAN_REVIEW_WINDOW
        if clusters or missing:
            cluster_prompt = prompts.review_cluster_prompt(
                clusters, kind=kind, lean=lean_clusters, missing=missing
            )
        else:
            cluster_prompt = ("End with the REVIEW line (elements = the candidate ids P1, P2 ... with verdict fixed / "
                              "ok / doubtful and the reason).")
        if phase_block:  # the candidates first: a small model answers what it reads first
            cluster_prompt = f"{phase_block}\n\n{cluster_prompt}"
        step(0.94, "unmodelled clusters")
        finished, result = ask(
            cluster_prompt,
            [],
            tool_call_limit(max(1, min(len(clusters) + len(missing) + len(phase.proposed() if phase else []), 8))),
            label="clusters",
        )
        report.batches += 1
        if finished:
            record_result(result, [], cluster_prompt)
            log(
                f"cluster turn: {len(result.summary)} changes, {len(result.tool_log)} tool calls"
            )
            if result.error is not None and result.error_kind in FATAL_KINDS:
                fatal = str(result.error)
                fatal_kind = str(result.error_kind or "")
        if phase is not None and phase_block and fatal is None:
            _photo_phase_apply(phase, result if finished else None)
    if phase is not None and phase_block and fatal is None and phase.auto and not any(
            candidate.answer or candidate.status != "proposed" for candidate in phase.candidates):
        # The inventory turn did not run (time / token limit of a slow local model): the candidates are system
        # turns that need no model call, so they are applied as measured (the same for every provider)
        if deadline - _now() >= MIN_TURN_S / 4:
            _photo_phase_apply(phase, None)
    if phase is not None:
        for candidate in phase.proposed():  # the inventory turn did not run (time / token limit, fatal error)
            candidate.status, candidate.note = "skipped", "the inventory turn did not run"
        link_photo_phase(phase, getattr(learning, "guard", None))
        report.photo_phase = phase.report()
        if holder is not None:
            holder["photo_phase"] = phase  # linked again after the guard's end rules (run_review)

    # open final turn over the whole storey / site (same tools, same QA)
    time_left = deadline - _now() >= MIN_TURN_S
    if (
        fatal is None
        and not stop_reason
        and time_left
        and (not token_budget or report.total_tokens < token_budget)
    ):
        limits = final_limits(
            budget["context_tokens"]
        )  # a small window gets a shorter final turn
        # a small known window: one turn per topic, each fits (an unknown window keeps the one open final turn)
        parts = final_parts(
            kind, budget["context_tokens"] if _window_reported(provider, info) else 0
        )
        # P4: ONE persistent session for the final turn(s); it starts with the compact overall summary and the chat
        # of this level continues it later (review_session.json)
        final_session, session_summary = _final_session_start(
            kind, scope, entries, todo, dossier_texts, realism_state, report, compact_visual
        )
        for number, part in enumerate(parts, start=1):
            if fatal is not None or deadline - _now() < MIN_TURN_S:
                break
            if token_budget and report.total_tokens >= token_budget:
                break
            part_entries = (
                entries
                if part is None
                else {
                    key: value
                    for key, value in entries.items()
                    if _entry_type(value) in part[1]
                }
            )
            changed = {
                key: value["action"]
                for key, value in part_entries.items()
                if value["action"] not in ("checked",)
            }
            summary = {
                "checked": len(checked),
                "total": len(rows),
                "changed": dict(list(changed.items())[: limits["changed"]]),
            }
            if len(changed) > limits["changed"]:
                summary["changed_more"] = len(changed) - limits["changed"]
            final_context = _final_context(domain, kind, cloud, part_entries, limits)
            if part is not None and part[0] != "rooms":
                final_context.pop(
                    "room_check", None
                )  # the room check belongs to the rooms part
            try:  # the score as it is now ("these checks still fail") and the request for the lessons of this project
                final_context.update(learning.final_context())
                if number < len(parts):
                    final_context.pop(
                        "lessons", None
                    )  # the lessons are asked for in the last part only
            except Exception as error:  # noqa: BLE001 - the final turn runs without it
                LOGGER.info(
                    "assistant review: score for the final turn unavailable (%s)",
                    type(error).__name__,
                )
            if realism_state is not None and number == len(parts):
                try:  # the photo hotspots that remain after the batches + the open todo items
                    with review_visual.LOCK:
                        realism_state.update(domain.load_base())
                    final_context["hotspots"] = review_visual.hotspot_rows(
                        realism_state, 6 if compact_visual else 16
                    )
                    fixed = {
                        key
                        for key, value in entries.items()
                        if value.get("action") in ("geometry_fixed", "type_changed", "deleted")
                    }
                    final_context["todo_open"] = [
                        {"id": item["id"], "issue": item["issue"]}
                        for item in todo
                        if item["id"] not in fixed
                    ][: 8 if compact_visual else 20]
                except Exception as error:  # noqa: BLE001 - the final turn runs without them
                    LOGGER.info(
                        "assistant review: final hotspots unavailable (%s)",
                        type(error).__name__,
                    )
            if kind == "outdoor" and number == len(parts):
                try:  # Buildings with geometry findings and the tool to repair them (same for every provider)
                    from samcloud.assistant.domains.outdoor_rebuild import review_building_candidates

                    final_context["building_candidates"] = review_building_candidates(
                        domain.load_base(), cloud, limit=6 if compact_visual else 12, project=getattr(domain, "project", None)
                    )
                except Exception as error:  # noqa: BLE001 - the final turn runs without them
                    LOGGER.info("assistant review: building candidates unavailable (%s)", type(error).__name__)
            if report.rejection_log:
                final_context["qa_retries"] = list(dict.fromkeys(
                    hint for entry in reversed(report.rejection_log) for hint in entry["what_would_pass"]
                ))[:2]
            if part:
                final_context["part"] = part[0]
            final_prompt = prompts.review_final_prompt(
                summary, kind=kind, context=final_context
            )
            if part is not None:
                final_prompt = (
                    f"Final check, part {number}/{len(parts)}: {part[2]}. Check and fix ONLY this part now; "
                    f"the other parts have their own turns.\n{final_prompt}"
                )
            if number == 1 and session_summary:
                final_prompt = f"{final_prompt}\n\n{session_summary}"  # the prompt head stays the same
            elif final_session is not None and final_session.session_id:
                final_session.resume_id = final_session.session_id  # the next part continues the same session
            step(
                0.95 + 0.05 * (number - 1) / len(parts),
                f"final check {number}/{len(parts)}",
            )
            finished, result = ask(
                final_prompt,
                [],
                limits["tool_calls"],
                label=f"final {number}/{len(parts)}",
                session=final_session,
            )
            report.batches += 1
            if finished and final_session is not None:
                if result.session_id:
                    final_session.session_id = str(result.session_id)
                    final_session.tools = sorted(set(final_session.tools) | set(result.tool_names or []))
                elif result.tool_names:
                    final_session.tools = sorted(set(final_session.tools) | set(result.tool_names))
            if finished:
                record_result(result, [], final_prompt)
                if result.error is None and holder is not None:
                    holder.setdefault("claims", {}).update(prompts.parse_review_checklist(result.reply))
                if result.error is not None:
                    log(
                        f"final turn {number}/{len(parts)}: {result.error_kind}: {str(result.error)[:200]}"
                    )
                    if result.error_kind == "context":
                        report.context_overflows += 1
                    if result.error_kind in FATAL_KINDS:
                        fatal = str(result.error)
                        fatal_kind = str(result.error_kind or "")
        _final_session_store(project, scope, kind, report, provider, final_session, session_summary, log)

    # Gate repair: before the end gate (score guard end rules, run in learning.finish) takes turns back for good,
    # the model gets the findings in its own repair turn(s) with the same tools; the edits go through the same QA gate
    # and score guard (record_result), a missing / broken answer leaves the take-back as planned
    guard = getattr(learning, "guard", None)
    if guard is not None and fatal is None and not stop_reason:
        from samcloud.assistant.gate_repair import run_gate_repair

        def gate_ask(prompt_text: str, tool_calls: int, label: str) -> Any:
            step(0.99, label)
            finished, result = ask(prompt_text, [], max(1, int(tool_calls)), label=label)
            report.batches += 1
            if not finished:
                log(f"{label}: no answer (the end gate decides as planned)")
                return None
            guard.next_label = label  # the score guard names the repair turn in its log / ledger
            record_result(result, [], prompt_text)
            if result.error is not None:
                log(f"{label}: {result.error_kind}: {str(result.error)[:200]}")
                if result.error_kind == "context":
                    report.context_overflows += 1
                # a provider error here does not fail the finished review: the end gate decides as planned
            return result

        def gate_time() -> bool:
            return (deadline - _now() >= MIN_TURN_S
                    and (not token_budget or report.total_tokens < token_budget))

        run_gate_repair(guard, gate_ask, settings=settings, log=log, can_continue=gate_time, kind=kind,
                        compact=bool(compact_visual))
    if kind == "indoor" and fatal is None:  # Review edits never leave furniture inside a wall body
        from samcloud.assistant.review_wall_guard import run_wall_guard

        report.wall_guard = run_wall_guard(project, scope, domain, backend, provider=report.provider,
                                           model=report.model, source=REPORT_SOURCE, log=log)
        if report.wall_guard.get("edit_id"):
            report.edit_ids.append(report.wall_guard["edit_id"])
    log(f"context overflows: {report.context_overflows}")

    report.elements_checked = len(checked & {str(row["id"]) for row in rows})
    report.open_elements = [str(row["id"]) for row in rows if str(row["id"]) not in checked]
    try:  # Reviewed / lean / skipped with the reasons
        report.coverage = coverage_report(rows, checked, lean_ids, priority,
                                          "time limit" if stop_reason == "limit" else str(stop_reason or ""))
        if lean_plan.switched_at is not None:
            report.coverage["lean_from_batch"] = lean_plan.switched_at
        log(f"coverage: {report.coverage['reviewed']} reviewed, {report.coverage['lean']} in lean batches, "
            f"{report.coverage['skipped']} skipped" + (f" ({report.coverage['skipped_reasons']})"
                                                      if report.coverage['skipped'] else ""))
    except Exception as error:  # noqa: BLE001
        LOGGER.info("assistant review: coverage not computed (%s)", type(error).__name__)
    if stop_reason == "limit":
        stop_reason = _text(
            "limit_hit",
            text=duration_text(timeout),
            count=max(0, report.elements_total - report.elements_checked),
        )
    report.elements = sorted(entries.values(), key=lambda entry: entry["id"])
    for entry in report.elements:
        action = entry["action"]
        if action == "geometry_fixed":
            report.geometry_fixed += 1
        elif action == "type_changed":
            report.type_changed += 1
        elif action == "deleted":
            report.deleted += 1
        elif action == "added":
            report.added += 1
        elif action == "doubtful":
            report.doubtful += 1
    if fatal is not None:
        report.reason = fatal
        report.stop_reason = fatal
        report.stop_error_kind = fatal_kind
        if report.elements_checked > 0:
            report.status = "incomplete"
        else:
            report.status = "failed"
    elif report.applied_edits > 0 or (
        report.elements_checked > 0 and stop_reason and fatal is None
    ):
        report.status = "ok"  # also when the time limit was hit: the edits so far stay, the rest is unchecked
        report.reason = stop_reason or (fatal or "")
    elif report.elements_checked > 0:
        report.status = "no_changes"
        report.reason = stop_reason
    else:
        report.status = "failed"
        report.reason = (
            stop_reason or fatal or _text("unexpected", detail="no batch finished")
        )
    step(1.0, report.status)


__all__ = [
    "REPORT_SOURCE",
    "ReviewReport",
    "gpu_plan",
    "make_batches",
    "report_path",
    "review_settings_active",
    "run_review",
    "setup_hint",
]
