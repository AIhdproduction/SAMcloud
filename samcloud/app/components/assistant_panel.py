# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""AI assistant panel of the /dxf page: shared selection, chat, coloured proposal preview, accept / discard, change list.

Only built by the page while :meth:`samcloud.assistant.service.AssistantService.is_available` is true; without it the
page and both viewers stay exactly as before (no panel, no extra props, no handlers).

One :class:`AssistantPanel` per page and level holds the state (selection, draft, last answer); it is rendered once,
as the one chat card below the DXF or the IFC view (:meth:`AssistantPanel.render`).  Both views show the same
selection and preview; selection and unsent text are kept per level (``_KEPT``) for the switch between the views.  After accept / undo the page updates the DXF and the IFC by itself; the card
shows that progress, the result and a retry button when an update failed (:meth:`AssistantPanel._update_box`).
With full control (tool tier ``"full"``) the service applies a change right after its passed QA: the card shows one
"Applied -- Undo" line instead of the accept buttons and starts the same automatic update as after an accept.

A question runs as an app-level task (:class:`_Turn`, one per project level), not bound to the card or the browser
connection that asked it: when the page or the panel is rebuilt while the model works (page refresh, reconnect, a second
tab), the finished turn is handed to every live panel of that level (:func:`_deliver_turn`), and a panel built during a
running turn shows the spinner and picks the result up itself (timer).  Everything shown comes from the service state
(``pending()``, ``chat()``), so a rebuilt panel always shows the pending proposal and the chat.

Coordinates: the 2D canvas works in plan-local units (``units_per_metre`` per metre), the service in plan metres and
the GLB of the IFC viewer in its model frame (IFC metres, Z up -> glTF Y up: ``(x, y, z) -> (x, z, -y)``, minus
``origin_offset_yup`` from ``props.json``; see ``samcloud.bim.viewer_export``).

Outdoor (drone) projects: the domain works in the LOCAL metres of its Scene and says where that frame sits with
``view_frame()["origin_offset"]`` (LV95 E / N and LN02 height of the local origin).  The 2D view is the SVG preview of
the published DXF (:meth:`AssistantPanel.attach_preview`): its picks arrive as LV95 E / N and its overlays are sent as
LV95 rings (local + offset).  The outdoor IFC is written in the local frame, so the IFC pick point maps to local metres
exactly like the indoor plan metres; only the absolute heights of the domain (LN02) lose the origin height for the
preview boxes.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import re
import weakref
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from nicegui import background_tasks, run, ui

from samcloud.app.components.assistant_queue import QueueBox, activity_line
from samcloud.app.i18n import current_language, t, translate_or
from samcloud.assistant.agent import ActivityProgress
from samcloud.dxf.text_language import element_names

LOGGER = logging.getLogger(__name__)

CHANGE_COLORS = {
    "added": "#4bc692",
    "removed": "#ef6b73",
    "moved": "#ffb74d",
    "modified": "#ffb74d",
}
MARK_COLOR = "#ff6ad5"  # "something is missing here" (every view)
MARK_HALF_M = 0.15  # half size of the marker box of a single place in the IFC viewer
WITHOUT_COLOR = "#d5dee6"  # the state without a change that is switched off in the view
SELECT_COLOR = "#26b7ef"  # selection outline in the DXF preview (the accent colour)
MAX_SELECTION = 20
UNDO_CONFIRM_COUNT = (
    5  # undo of an edit that touched more elements (or deleted some) asks first
)
CHAT_LIMIT = 40
_UPDATE_KEYS = {
    "export": "assistant.panel.update_dxf",
    "export_ifc": "assistant.panel.update_ifc",
    "run_all": "assistant.panel.update_all",
}
"""Job action of the automatic update after accept / undo -> its progress text in the chat card."""
ENV_ACTION_PREFIX = "env:"  # outdoor: the fast environment run (``env:<steps>[:cad_only]``) updates DXF and IFC together
DETAIL_LIMIT = 4
_EMPTY_PREVIEW: dict[str, list[dict[str, Any]]] = {
    "added": [],
    "removed": [],
    "moved": [],
}
_FIELD_ORDER = (
    "width_m",
    "sill_m",
    "head_m",
    "thickness_m",
    "wall_thickness_m",
    "length_m",
    "height_m",
    "size_m",
    "center",
    "centreline",
    "angle_deg",
    "axis_deg",
    "name",
    "label",
    "semantic_label",
    "area_m2",
    "wall_kind",
    "host_wall_id",
    "layer",
    "label_point",
)
_ADDED_FIELDS = ("width_m", "size_m", "length_m", "height_m", "center")
_OUTDOOR_KINDS = frozenset(
    {"tree", "manhole", "fence", "site_wall", "curb", "pavement", "building", "terrain"}
)
_OUTDOOR_FIELDS = (
    "height",
    "crown_diameter",
    "trunk_diameter",
    "crown_shape",
    "diameter",
    "cover_ln02",
    "thickness",
    "width",
    "gutter_width",
    "length",
    "base_ln02",
    "top_ln02",
    "type",
    "pavement_kind",
    "trunk",
    "center",
    "start",
    "end",
    "area_m2",
)
"""Snapshot fields of outdoor elements (``outdoor_edits.snapshot``) shown as 'Height 5.80 → 7.80 m'."""
_OUTDOOR_METRES = frozenset(
    {
        "height",
        "crown_diameter",
        "trunk_diameter",
        "diameter",
        "cover_ln02",
        "thickness",
        "width",
        "gutter_width",
        "length",
        "base_ln02",
        "top_ln02",
    }
)
_OUTDOOR_ADDED = (
    "height",
    "crown_diameter",
    "diameter",
    "length",
    "thickness",
    "trunk",
    "center",
)
_CLAIMED_CHANGE = re.compile(
    r"\b(geändert|umbenannt|gelöscht|entfernt|verschoben|hinzugefügt|gesetzt|angepasst|verbreitert|verschmälert|"
    r"changed|renamed|deleted|removed|moved|added|updated|widened|narrowed)\b",
    re.IGNORECASE,
)

_STYLE = """
<style>
.sam-ai-card { border-left:3px solid var(--sam-accent)!important; }
.sam-ai-section { font-size:11px; text-transform:uppercase; letter-spacing:.7px; color:var(--sam-muted); font-weight:600; }
.sam-ai-chat { max-height:300px; overflow-y:auto; display:flex; flex-direction:column-reverse; } /* starts at the newest */
.sam-ai-chat > div { display:flex; flex-direction:column; gap:6px; padding:2px 4px 2px 0; }
.sam-ai-msg { padding:6px 10px; border-radius:7px; font-size:13px; line-height:1.45; white-space:pre-wrap; overflow-wrap:anywhere; max-width:92%; }
.sam-ai-msg.is-user { align-self:flex-end; background:rgba(38,183,239,.13); border:1px solid #24719b; }
.sam-ai-msg.is-assistant { align-self:flex-start; background:#0b1722; border:1px solid var(--sam-line); }
.sam-ai-who { display:block; font-size:10px; letter-spacing:.5px; text-transform:uppercase; color:var(--sam-muted); margin-bottom:2px; }
.sam-ai-box { border:1px solid var(--sam-line); border-radius:8px; padding:10px 12px; background:#0b1722; }
.sam-ai-change { display:flex; gap:8px; align-items:baseline; font-size:13px; padding:4px 0; border-bottom:1px solid var(--sam-line-soft); min-width:0; }
.sam-ai-change:last-child { border-bottom:0; }
.sam-ai-badge { font-size:11px; padding:1px 8px; border-radius:10px; border:1px solid; white-space:nowrap; flex:none; }
.sam-ai-badge.is-added, .sam-ai-badge.is-active { color:#4bc692; border-color:#2f7d5c; background:rgba(75,198,146,.10); }
.sam-ai-badge.is-removed { color:#ef6b73; border-color:#9b3c43; background:rgba(239,107,115,.10); }
.sam-ai-badge.is-moved, .sam-ai-badge.is-modified, .sam-ai-badge.is-stale { color:#ffb74d; border-color:#a8752b; background:rgba(255,183,77,.10); }
.sam-ai-badge.is-undone { color:var(--sam-muted); border-color:#456176; }
.sam-ai-dot { width:10px; height:10px; border-radius:2px; display:inline-block; flex:none; }
.sam-ai-detail { color:var(--sam-muted); font-size:12px; overflow-wrap:anywhere; min-width:0; }
.sam-ai-history { max-height:420px; overflow-y:auto; padding-right:4px; }
.sam-ai-edit { border-bottom:1px solid var(--sam-line-soft); padding:6px 0; }
.sam-ai-edit:last-child { border-bottom:0; }
.sam-ai-chips .q-chip { margin:0; }
.sam-ai-thumb { width:72px; height:72px; object-fit:cover; border-radius:6px; border:1px solid var(--sam-line); display:block; }
.sam-ai-pick { padding:0!important; min-height:0; }
.sam-ai-step { border-left:3px solid var(--sam-accent); padding-left:10px; }
</style>
"""


# ------------------------------------------------------------------------------------------------- coordinate helpers


def plan_to_model(x: float, y: float, z: float, offset: list[float]) -> list[float]:
    """Plan metres (x, y) + absolute height z -> GLB model frame (Y up, origin offset removed)."""
    return [float(x) - offset[0], float(z) - offset[1], -float(y) - offset[2]]


def model_to_plan(point: list[float], offset: list[float]) -> list[float]:
    """GLB model frame point -> plan metres [x, y] (inverse of :func:`plan_to_model` without the height)."""
    return [
        round(float(point[0]) + offset[0], 4),
        round(-(float(point[2]) + offset[2]), 4),
    ]


def rings_of(value: Any) -> list[list[list[float]]]:
    """One ring (``[[x, y], ...]``, indoor) or several rings (``[[[x, y], ...], ...]``, outdoor elements) -> a list of
    rings; empty for None / empty values."""
    if not value:
        return []
    try:
        first = value[0]
        nested = bool(first) and isinstance(first[0], (list, tuple))
    except (TypeError, IndexError, KeyError):
        return []
    return [ring for ring in value if ring] if nested else [value]


def shift_ring(ring: list[list[float]], offset: list[float]) -> list[list[float]]:
    """Ring in local metres -> map coordinates (``+ offset``; outdoor: LV95 E / N)."""
    return [
        [
            round(float(point[0]) + float(offset[0]), 4),
            round(float(point[1]) + float(offset[1]), 4),
        ]
        for point in ring
    ]


def model_box(
    ring: list[list[float]], z_min: float, z_max: float, offset: list[float], color: str
) -> dict[str, Any]:
    """Axis-aligned box of a plan ring (metres; or several rings, see :func:`rings_of`) between two heights, in the GLB
    model frame."""
    points = [point for item in rings_of(ring) for point in item]
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    low = plan_to_model(min(xs), max(ys), float(z_min), offset)
    high = plan_to_model(max(xs), min(ys), float(z_max), offset)
    return {
        "min": [min(a, b) for a, b in zip(low, high)],
        "max": [max(a, b) for a, b in zip(low, high)],
        "color": color,
    }


def _scale_ring(
    ring: list[list[float]] | None, factor: float
) -> list[list[float]] | None:
    if not ring:
        return None
    return [
        [round(float(x) * factor, 4), round(float(y) * factor, 4)] for x, y, *_ in ring
    ]


def _origin_offset(props_data: dict[str, Any] | None) -> list[float]:
    raw = (props_data or {}).get("origin_offset_yup")
    try:
        values = [float(value) for value in raw]  # type: ignore[union-attr]
    except (TypeError, ValueError):
        return [0.0, 0.0, 0.0]
    return values if len(values) == 3 else [0.0, 0.0, 0.0]


# ------------------------------------------------------------------------------------------------- text helpers


def _group(value: int) -> str:
    return f"{int(value):,}".replace(",", " ")


def _money(cost: float) -> str:
    if cost >= 1.0:
        return f"{cost:.2f}"
    if cost >= 0.001 or cost == 0.0:
        return f"{cost:.3f}"
    return f"{cost:.4f}"


def usage_text(result: Any) -> str | None:
    """'1 234 in / 210 out · 16 414 / 32 768 tokens context · ≈ $0.004' (Ollama: 'local' instead of a price); None
    without usage.  The context part (largest request of the turn / context window) only when both are known."""
    usage = getattr(result, "usage", None)
    tokens_in = int(getattr(usage, "input_tokens", 0) or 0)
    tokens_out = int(getattr(usage, "output_tokens", 0) or 0)
    cost = getattr(result, "cost_usd", None)
    try:
        prompt_tokens = int(getattr(result, "prompt_tokens", 0) or 0)
        window = int(getattr(result, "context_window", 0) or 0)
    except (TypeError, ValueError):
        prompt_tokens = window = 0
    has_context = prompt_tokens > 0 and window > 0
    if not tokens_in and not tokens_out and cost is None and not has_context:
        return None
    parts = [
        t("assistant.panel.usage", input=_group(tokens_in), output=_group(tokens_out))
    ]
    if has_context:
        parts.append(
            t(
                "assistant.panel.context_use",
                used=_group(prompt_tokens),
                window=_group(window),
            )
        )
    if str(getattr(result, "provider", "")) == "ollama":
        parts.append(t("assistant.panel.local"))
    elif cost is not None:
        parts.append(t("assistant.panel.cost", cost=_money(float(cost))))
    else:
        parts.append(t("assistant.panel.cost_unknown"))
    return " · ".join(parts)


def error_title(kind: str | None) -> str:
    """Short translated title of an ``error_kind`` (generic title for unknown kinds)."""
    return (
        translate_or(
            f"assistant.panel.error_kind.{kind}", t("assistant.panel.error_title")
        )
        if kind
        else t("assistant.panel.error_title")
    )


def _format_value(name: str, value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        unit = (
            " m²"
            if name.endswith("_m2")
            else " m"
            if name.endswith("_m")
            else "°"
            if name.endswith("_deg")
            else ""
        )
        return f"{float(value):.2f}{unit}"
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(item, (list, tuple)) for item in value):
            return " – ".join(_format_value("", item) for item in value)
        if all(isinstance(item, (int, float)) for item in value):
            text = " / ".join(f"{float(item):.2f}" for item in value)
            return (
                f"({text})"
                if name in ("", "center", "label_point")
                else f"{text} m"
                if name.endswith("_m")
                else text
            )
    return str(value)


def element_ref(entry: dict[str, Any]) -> str:
    """The name of a changed element in the UI: its short display label (outdoor ``ref``, e.g. 'B9') or its id."""
    for source in (entry, entry.get("after") or {}, entry.get("before") or {}):
        ref = source.get("ref") if isinstance(source, dict) else None
        if ref:
            return str(ref)
    return str(entry.get("element_id", ""))


def change_title(entry: dict[str, Any]) -> str:
    """'Door O001' / 'Furniture F001 (Tisch)' / 'Tree B9' (outdoor: the short label) for a summary entry."""
    kind = str(entry.get("kind") or "")
    snapshot = entry.get("after") or entry.get("before") or {}
    sub = str(snapshot.get("type") or kind) if kind == "opening" else kind
    label = translate_or(f"assistant.panel.kind.{sub}", sub)
    name = (
        element_names(
            snapshot.get("label") or snapshot.get("name"),
            snapshot.get("label_en") or snapshot.get("name_en"),
        )["en" if current_language() == "en" else "de"]
        if kind in ("furniture", "room", "ceiling_object")
        else None
    )
    text = f"{label} {element_ref(entry)}".strip()
    return f"{text} ({name})" if name else text


def _outdoor_value(name: str, value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return (
            _format_value("", value) if isinstance(value, (list, tuple)) else str(value)
        )
    return f"{float(value):.2f}"


def _outdoor_details(
    before: dict[str, Any], after: dict[str, Any], change: str
) -> list[str]:
    """'Height 5.80 → 7.80 m' lines of an outdoor element (unit once, at the end)."""
    lines = []
    names = _OUTDOOR_ADDED if change == "added" else _OUTDOOR_FIELDS
    for name in names:
        label = translate_or(f"assistant.panel.field.{name}", name)
        unit = (
            " m" if name in _OUTDOOR_METRES else (" m²" if name.endswith("_m2") else "")
        )
        if change == "added":
            if after.get(name) is not None:
                lines.append(f"{label} {_outdoor_value(name, after[name])}{unit}")
        elif before.get(name) != after.get(name) and (name in before or name in after):
            lines.append(
                f"{label} {_outdoor_value(name, before.get(name))} → {_outdoor_value(name, after.get(name))}{unit}"
            )
    return lines


def change_details(entry: dict[str, Any]) -> list[str]:
    """'Width 0.80 m → 0.90 m' lines of a summary entry (at most DETAIL_LIMIT plus a '+n more' line)."""
    before = entry.get("before") or {}
    after = entry.get("after") or {}
    change = str(entry.get("change") or "")
    lines: list[str] = []
    if change == "removed":
        return lines
    if str(entry.get("kind") or "") in _OUTDOOR_KINDS:
        lines = _outdoor_details(before, after, change)
    elif change == "added":
        for name in _ADDED_FIELDS:
            if after.get(name) is not None:
                lines.append(
                    f"{translate_or(f'assistant.panel.field.{name}', name)} {_format_value(name, after[name])}"
                )
    else:
        for name in _FIELD_ORDER:
            if before.get(name) != after.get(name) and (
                name in before or name in after
            ):
                label = translate_or(f"assistant.panel.field.{name}", name)
                lines.append(
                    f"{label} {_format_value(name, before.get(name))} → {_format_value(name, after.get(name))}"
                )
    if len(lines) > DETAIL_LIMIT:
        lines = lines[:DETAIL_LIMIT] + [
            t("assistant.panel.summary_more", count=len(lines) - DETAIL_LIMIT)
        ]
    return lines


def claims_change(reply: str | None) -> bool:
    """True when a reply reads as if the plan had been changed (de / en past participles such as 'umbenannt',
    'renamed'); used only to warn when the turn produced no proposal.  The model's text itself is never altered."""
    return bool(_CLAIMED_CHANGE.search(str(reply or "")))


def _history_message(error: Any) -> str:
    key = str(getattr(error, "key", "") or "")
    params = dict(getattr(error, "params", None) or {})
    params.pop("key", None)
    if key:
        try:
            text = translate_or(key, "", **params)
        except (KeyError, IndexError, ValueError):
            text = ""
        if text:
            return text
    return str(error)


def _change_error(error: Exception) -> str:
    return _history_message(error) if getattr(error, "key", "") else t("assistant.agent.unexpected", detail=type(error).__name__)


def _pick_error(error: Exception) -> str:
    """Why a click selected nothing, e.g. in a page that still shows a storey detected again since."""
    return _history_message(error) if getattr(error, "key", "") else t("assistant.panel.pick_failed")


def _history_item(change: dict[str, Any]) -> str:
    """'Door O001 (changed)' for one change of an edit in the change list; outdoor elements with their short label and the
    changed values ('Tree B9 (changed): Height 5.80 → 7.80 m')."""
    kind = str(change.get("kind") or "")
    state = str(change.get("change") or "")
    text = (
        f"{translate_or(f'assistant.panel.kind.{kind}', kind)} {element_ref(change)} "
        f"({translate_or(f'assistant.panel.change.{state}', state)})"
    )
    if kind in _OUTDOOR_KINDS and (change.get("before") or change.get("after")):
        details = [line for line in change_details(change) if line]
        if details:
            text += ": " + " · ".join(details)
    return text


_FILES_JS = """(event) => {
  const files = [...(event.%s?.files || [])];
  if (!files.length) return;
  event.preventDefault();
  getElement(%d).$refs.qRef.addFiles(files);
}"""
"""Pasted / dropped files go through the (hidden) upload field, so they get the same checks as chosen ones."""


@lru_cache(maxsize=128)
def _thumb(project: Path, photo_id: str) -> str:
    """Small preview of a stored own photo as a data URL ('' when the file is gone)."""
    import base64
    import io

    from PIL import Image

    from samcloud.assistant.user_photos import path_of

    path = path_of(project, photo_id)
    if path is None:
        return ""
    with Image.open(path) as image:
        image.thumbnail((144, 144))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _selection_key(selection: dict[str, Any]) -> tuple[str, str] | None:
    if selection.get("type") == "element" and selection.get("id"):
        return str(selection.get("kind") or ""), str(selection["id"])
    return None


# ------------------------------------------------------------------------------------------------------ turns


@dataclass
class _Turn:
    """One question of a project level, running independently of the panel that asked it."""

    seq: int
    done: bool = False
    result: Any = None
    exports_started: bool = (
        False  # the automatic update after a directly applied change was requested once
    )
    task: Any = field(default=None, repr=False)
    progress: ActivityProgress = field(default_factory=ActivityProgress)


_TURNS: dict[tuple[str, str], _Turn] = {}
_PANELS: dict[tuple[str, str], "weakref.WeakSet[AssistantPanel]"] = {}
_KEPT: dict[tuple[str, str], dict[str, Any]] = {}
"""Selection and unsent text per project level: a panel built later (other view, page reload) starts with them."""
_TURN_SEQ = itertools.count(1)
TURN_POLL_S = 0.5


def _level_key(service: Any) -> tuple[str, str]:
    try:
        project = str(Path(service.project).resolve())
    except (OSError, TypeError, ValueError):
        project = str(getattr(service, "project", ""))
    return project, str(getattr(service, "level_id", ""))


def running_turn(service: Any) -> _Turn | None:
    """The unfinished question of the service's project level, if any."""
    turn = _TURNS.get(_level_key(service))
    return turn if turn is not None and not turn.done else None


def live_panels(key: tuple[str, str]) -> list["AssistantPanel"]:
    """Panels of a project level whose card is shown in a connected page."""
    return [panel for panel in list(_PANELS.get(key, ())) if panel.is_live()]


def forget_level(project: Path | str, level_id: str) -> None:
    """A storey was deleted or detected again: a later one with the same id must not start with its unsent text, selection and
    open proposal."""
    from samcloud.assistant.service import _PENDING, _key

    key = _level_key(SimpleNamespace(project=project, level_id=level_id))
    _KEPT.pop(key, None)
    _TURNS.pop(key, None)
    _PENDING.pop(_key(Path(project), level_id), None)


def _give_back(key: tuple[str, str], prompt: str) -> None:
    """A question that failed: its text goes back into every empty field of the level, also of a page built meanwhile or
    later.  Text typed since then stays."""
    kept = _KEPT.setdefault(key, {})
    for state in (kept, *(vars(panel) for panel in list(_PANELS.get(key, ())))):
        if not str(state.get("draft") or "").strip():
            state["draft"] = prompt


async def _run_turn(
    service: Any,
    turn: _Turn,
    prompt: str,
    selection: list[dict[str, Any]],
    allow_manual: bool,
    extra: dict[str, Any],
) -> None:
    from samcloud.assistant import service as service_module

    result = None
    service_key = getattr(service, "_key", None)
    if service_key is not None:
        with service_module._STATE_LOCK:
            service_module._TURN_PROGRESS[service_key] = turn.progress
    try:
        result = await run.io_bound(
            service.ask, prompt, selection, allow_manual=allow_manual, **extra
        )
    except Exception as error:  # noqa: BLE001 - never a stack trace in the UI
        LOGGER.warning("assistant panel: request failed (%s)", type(error).__name__)
        from samcloud.assistant.agent import TurnResult

        result = TurnResult(
            error=t("assistant.panel.unexpected", detail=type(error).__name__),
            error_kind="unexpected",
        )
    finally:  # also when the app shuts down mid-turn: waiting panels stop their spinner
        if service_key is not None:
            with service_module._STATE_LOCK:
                if service_module._TURN_PROGRESS.get(service_key) is turn.progress:
                    service_module._TURN_PROGRESS.pop(service_key, None)
        if result is None or result.error:
            _give_back(_level_key(service), prompt)
        turn.result = result
        turn.done = True


def _deliver_turn(
    key: tuple[str, str],
    turn: _Turn,
    origin: "AssistantPanel | None" = None,
    clear_draft: str | None = None,
) -> None:
    """Show a finished turn in every live panel waiting for it; the first one starts the automatic update of a directly
    applied change.  Without any live panel the asking panel still starts it (the change is applied already)."""
    targets = [panel for panel in live_panels(key) if panel.awaiting == turn.seq]
    if not targets and origin is not None and origin.awaiting == turn.seq:
        targets = [origin]
    for panel in targets:
        primary = not turn.exports_started
        if primary:
            turn.exports_started = True
        panel.show_turn(
            turn.result,
            primary=primary,
            clear_draft=clear_draft if panel is origin else None,
        )


# ----------------------------------------------------------------------------------------------------------- panel


class AssistantPanel:
    """State and UI of the assistant for one project level on the /dxf page."""

    def __init__(
        self,
        service: Any,
        *,
        request_exports: Callable[[], bool],
        jobs_running: Callable[[], bool],
        export_state: Callable[[], tuple[str | None, list[str]]] | None = None,
        export_outcome: Callable[[], dict[str, Any]] | None = None,
        ifc_export: bool = True,
    ) -> None:
        self.service = service
        self.level_id = str(service.level_id)
        self.request_exports = request_exports
        self.jobs_running = jobs_running
        self.export_state = export_state or (lambda: (None, []))
        # {"state": None | "done" | "failed", "error": str | None, "plan_stale": bool} of the last automatic update
        self.export_outcome = export_outcome or (
            lambda: {"state": None, "error": None, "plan_stale": False}
        )
        self.ifc_export = ifc_export
        self.selection: list[dict[str, Any]] = []
        self.draft = ""
        self.busy = False
        self.storing = False  # an accept / undo runs in a worker thread (it measures the scan again, which takes seconds)
        self.result: Any = None  # TurnResult of the last question of this panel
        self.manual_dismissed = False
        self.last_prompt = ""
        self.last_selection: list[dict[str, Any]] = []
        self.last_extra: dict[str, Any] = {}  # photos / locate of the last question ("place it anyway" asks it again)
        self.mark_mode = False  # clicks mark "something is missing here" instead of selecting
        self.mark_kind: str | None = None
        self.mark_what = ""
        self.guided = False  # the numbered "Adjust" steps are open
        self.goal = "element"
        self.photos: list[dict[str, Any]] = []  # attached to the next question: {"id", "thumb", "view"}
        self.photos_seen: bool | None = None  # whether the chosen model gets photos (None = not asked yet)
        self._preview_boxes: list[dict[str, Any]] = []
        self.accept_notes: list[str] = []
        self.canvas: Any = None
        self.units_per_metre = 1.0
        self.viewer: Any = None
        self.offset = [0.0, 0.0, 0.0]
        self.preview_view: Any = None  # outdoor: the SVG preview of the published DXF (LV95 picks and overlays)
        self.map_offset: list[float] | None = (
            None  # view_frame()["origin_offset"] (local -> LV95 / LN02), read once
        )
        self._lock_buttons: list[Any] = []
        self._lock_hints: list[Any] = []
        self._export_labels: list[Any] = []
        self._locked: bool | None = None
        self._card: Any = None
        self._activity_label: Any = None
        self.awaiting: int | None = (
            None  # seq of the running turn this panel shows the spinner for
        )
        pending = service.pending()
        if (
            pending is not None
        ):  # a proposal from an earlier visit of the page stays visible
            self.result = pending
        self.key = _level_key(service)
        self.text_area: Any = None
        self.queue = QueueBox(self)  # the collected requests, below the question
        _PANELS.setdefault(self.key, weakref.WeakSet()).add(self)
        kept = _KEPT.get(self.key, {})
        self.draft = kept.get("draft", "")
        if kept.get("selection"):
            self.selection = list(kept["selection"])
            self._refresh_selection()  # the plan may have changed since
        else:
            self.selection = self._open_markings()
        self.photos = list(kept.get("photos") or [])
        ui.timer(1.0, self._remove_unsent_photos, once=True)
        turn = running_turn(service)
        if (
            turn is not None
        ):  # built while a question runs (page rebuilt / reconnected): wait for it, then show it
            self.busy = True
            self.awaiting = turn.seq
        ui.add_head_html(_STYLE)

    def is_live(self) -> bool:
        """True while the card of this panel is shown in a connected page."""
        card = self._card
        if card is None or card.is_deleted:
            return False
        client = card._client() if hasattr(card, "_client") else None
        return client is not None and not client.is_deleted

    def _context(self) -> Any:
        """UI context for notifications after an await (the card; nothing when it is gone)."""
        return self._card if self.is_live() else nullcontext()

    # ------------------------------------------------------------------------------------------ viewer wiring
    @property
    def outdoor(self) -> bool:
        """True for the outdoor (drone) domain: LV95 preview, outdoor wording."""
        try:
            return str(getattr(self.service, "domain_kind", "") or "") == "outdoor"
        except Exception:  # noqa: BLE001 - an unreadable domain counts as indoor wording
            return False

    def frame_offset(self) -> list[float]:
        """``[E, N, H]`` of the domain's local origin (``view_frame()["origin_offset"]``); zeros indoors / unreadable."""
        if self.map_offset is None:
            try:
                raw = self.service.view_frame().get("origin_offset")
                values = [float(value) for value in raw] if raw is not None else []
            except Exception as error:  # noqa: BLE001 - an unreadable model only disables the conversion
                LOGGER.warning(
                    "assistant panel: view frame unreadable (%s)", type(error).__name__
                )
                values = []
            self.map_offset = (
                (values + [0.0, 0.0, 0.0])[:3] if values else [0.0, 0.0, 0.0]
            )
        return self.map_offset

    def attach_preview(self, view: Any) -> None:
        """Outdoor: picking and overlays in the SVG preview of the published DXF.

        ``view`` (built by the page) has ``set_overlay(selection=..., preview=...)`` with LV95 items (``{"ring": [[e, n],
        ...] | "point": [e, n], "color", "dashed", "fill", "width"}``) and ``is_deleted``; the page forwards its clicks to
        :meth:`on_preview_pick`."""
        self.preview_view = view
        self.frame_offset()
        self.sync_views()

    def attach_canvas(self, canvas: Any) -> None:
        """Enable click picking on the 2D result canvas and show the current selection / preview there."""
        self.canvas = canvas
        try:
            self.units_per_metre = float(
                self.service.view_frame().get("units_per_metre") or 1.0
            )
        except Exception as error:  # noqa: BLE001 - an unreadable plan only disables the overlays
            LOGGER.warning(
                "assistant panel: plan unreadable (%s)", type(error).__name__
            )
            self.units_per_metre = 1.0
        canvas.set_pick_enabled(True)
        canvas.on("pick", self.on_canvas_pick)
        canvas.on("without_failed", lambda _event: self.queue.show_all_again())
        if self.mark_mode:
            canvas.set_mark_mode(True)
        self.sync_views()

    def attach_viewer(self, viewer: Any, props_data: dict[str, Any] | None) -> None:
        """Enable assistant picking in the IFC viewer (with ctrl and hit point) and show selection / preview there."""
        self.viewer = viewer
        self.offset = _origin_offset(props_data)
        floor = None
        try:
            floor_z = self.service.view_frame().get("floor_z")
            floor = None if floor_z is None else float(floor_z) - self.offset[1]
        except Exception as error:  # noqa: BLE001
            LOGGER.warning(
                "assistant panel: plan unreadable (%s)", type(error).__name__
            )
        viewer.set_pick_enabled(True, floor)
        viewer.on("pick", self.on_ifc_pick)
        self.sync_views()

    # ------------------------------------------------------------------------------------------ selection
    def on_canvas_pick(self, event: Any) -> None:
        args = event.args or {}
        try:
            x = float(args["x"]) / self.units_per_metre
            y = float(args["y"]) / self.units_per_metre
            if self.mark_mode:
                corner = (args.get("x2"), args.get("y2"))
                self.mark_missing(x, y, view="plan", corner=None if None in corner else (
                    float(corner[0]) / self.units_per_metre, float(corner[1]) / self.units_per_metre))
                return
            selection = self.service.hit_test(x, y)
        except Exception as error:  # noqa: BLE001 - a broken plan or a bad event never breaks the page
            LOGGER.warning("assistant panel: 2D pick failed (%s)", type(error).__name__)
            ui.notify(_pick_error(error), type="warning")
            return
        self.apply_pick(selection, bool(args.get("ctrl")))

    def on_preview_pick(self, e: float, n: float, ctrl: bool = False) -> None:
        """A click in the outdoor DXF preview at LV95 (e, n): the element there, else a point (chip in LV95)."""
        try:
            offset = self.frame_offset()
            if self.mark_mode:
                self.mark_missing(float(e) - offset[0], float(n) - offset[1], view="preview")
                return
            selection = self.service.hit_test(
                float(e) - offset[0], float(n) - offset[1]
            )
        except Exception as error:  # noqa: BLE001 - a broken model or a bad event never breaks the page
            LOGGER.warning(
                "assistant panel: preview pick failed (%s)", type(error).__name__
            )
            ui.notify(_pick_error(error), type="warning")
            return
        self.apply_pick(selection, bool(ctrl))

    def on_ifc_pick(self, event: Any) -> None:
        args = event.args or {}
        if (
            "ctrl" not in args and "point" not in args
        ):  # an old client without assistant picking
            return
        point = args.get("point")
        plan_point = (
            model_to_plan(point, self.offset)
            if isinstance(point, (list, tuple)) and len(point) >= 3
            else None
        )
        if self.mark_mode:
            if plan_point is None:
                ui.notify(t("assistant.panel.pick_failed"), type="warning")
            else:
                self.mark_missing(*plan_point, z=float(point[1]) + self.offset[1], view="ifc")
            return
        try:
            selection = self.service.selection_from_global_id(
                str(args.get("global_id") or ""), plan_point
            )
        except Exception as error:  # noqa: BLE001
            LOGGER.warning("assistant panel: 3D pick failed (%s)", type(error).__name__)
            ui.notify(_pick_error(error), type="warning")
            return
        if selection.get("type") == "unknown":
            # neither a plan element nor a point: a plain click clears the selection and its highlight (like a click
            # into empty space; the page's property panel shows the clicked element or "nothing"); Ctrl+click keeps it
            ui.notify(
                t(
                    "assistant.panel.unknown_selection_outdoor"
                    if self.outdoor
                    else "assistant.panel.unknown_selection"
                ),
                type="warning",
            )
            if not args.get("ctrl"):
                self.clear_selection()
            return
        self.apply_pick(selection, bool(args.get("ctrl")))

    def _open_markings(self) -> list[dict[str, Any]]:
        markings = getattr(self.service, "markings", None)
        if not callable(markings):
            return []
        collected = self.queue.marking_ids()
        return [item for item in markings() if str(item.get("id")) not in collected][:MAX_SELECTION]

    def set_mark_mode(self, active: bool) -> None:
        """Clicks in every view mark something missing (True) or select elements (False)."""
        self.mark_mode = bool(active)
        if self.canvas is not None and not self.canvas.is_deleted:
            self.canvas.set_mark_mode(self.mark_mode)
        self.mark_row.refresh()

    def mark_missing(self, x: float, y: float, z: float | None = None, *, view: str,
                     corner: tuple[float, float] | None = None) -> None:
        """Store "something is missing here" (a place, or the rectangle to ``corner``) and add it to the selection."""
        from samcloud.assistant.history import HistoryError
        from samcloud.assistant.markings import rectangle

        if len(self.selection) >= MAX_SELECTION:
            ui.notify(t("assistant.marking.too_many", count=MAX_SELECTION), type="warning")
            return
        ring = None
        if corner is not None:
            ring = rectangle(x, y, *corner)
            x, y = (x + corner[0]) / 2.0, (y + corner[1]) / 2.0
        try:
            marking = self.service.add_marking(x, y, z, ring=ring, kind=self.mark_kind, what=self.mark_what, view=view)
        except HistoryError as error:
            ui.notify(_history_message(error), type="warning")
            return
        except (OSError, ValueError) as error:
            LOGGER.warning("assistant panel: marking not stored (%s)", type(error).__name__)
            ui.notify(t("assistant.panel.pick_failed"), type="warning")
            return
        self.selection = [*self.selection, marking]
        self.selection_changed()

    def apply_pick(self, selection: dict[str, Any], add: bool) -> None:
        """Plain click replaces the selected elements and points (markings of missing things stay); Ctrl+click toggles
        an element / adds a point."""
        if selection.get("type") not in ("element", "point"):
            return
        key = _selection_key(selection)
        if not add:
            self.selection = [selection, *(item for item in self.selection if item.get("type") == "missing")][:MAX_SELECTION]
        elif key is not None and any(
            _selection_key(item) == key for item in self.selection
        ):
            self.selection = [
                item for item in self.selection if _selection_key(item) != key
            ]
        elif len(self.selection) < MAX_SELECTION:
            self.selection = [*self.selection, selection]
        self.selection_changed()

    def remove_selection(self, index: int) -> None:
        if 0 <= index < len(self.selection):
            if not self._drop_markings([self.selection[index]]):
                return
            self.selection = [
                item
                for position, item in enumerate(self.selection)
                if position != index
            ]
            self.selection_changed()

    def _drop_markings(self, items: list[dict[str, Any]]) -> bool:
        """Delete the stored markings among ``items``; False (with a message) when that is not possible right now."""
        from samcloud.assistant.history import HistoryError

        try:
            for item in items:
                if item.get("type") == "missing":
                    self.service.remove_marking(str(item["id"]))
        except (HistoryError, OSError) as error:
            ui.notify(_history_message(error) if isinstance(error, HistoryError) else str(error), type="warning")
            return False
        return True

    def clear_selection(self) -> None:
        if not self._drop_markings(self.selection):
            return
        self.selection = []
        self.selection_changed()

    def _keep(self) -> None:
        _KEPT[self.key] = {"selection": list(self.selection), "draft": self.draft, "photos": list(self.photos)}

    def selection_changed(self) -> None:
        self._keep()
        self.sync_selection()
        self.chips.refresh()
        self.photo_row.refresh()

    # ------------------------------------------------------------------------------------------ viewer sync
    def sync_views(self) -> None:
        self.sync_selection()
        self.sync_preview()

    def sync_selection(self) -> None:
        try:
            asked = [item for item in self._candidates() if item not in self.selection]
            outlines = self.service.outlines_for([*self.selection, *asked])
            global_ids = self.service.global_ids_for([*self.selection, *asked])
        except Exception as error:  # noqa: BLE001
            LOGGER.warning(
                "assistant panel: selection outlines failed (%s)", type(error).__name__
            )
            outlines, global_ids = [], []
        if self.canvas is not None and not self.canvas.is_deleted:
            factor = self.units_per_metre
            items = []
            for item in outlines:
                colour = {"color": MARK_COLOR} if item.get("missing") else {}
                if item.get("ring"):
                    items.append({"ring": _scale_ring(item["ring"], factor), **colour})
                elif item.get("point"):
                    items.append(
                        {
                            "point": [
                                round(float(item["point"][0]) * factor, 4),
                                round(float(item["point"][1]) * factor, 4),
                            ],
                            **colour,
                        }
                    )
            for number in self.queue.numbers:
                x, y = number["point"]
                items.append({**number, "point": [round(x * factor, 4), round(y * factor, 4)]})
            self.canvas.set_selection_overlay(items)
        if self.viewer is not None and not self.viewer.is_deleted:
            self.viewer.set_selected_many(global_ids)
            self.viewer.set_boxes([*self._preview_boxes, *self._marking_boxes()])
        if self.preview_view is not None and not self.preview_view.is_deleted:
            offset = self.frame_offset()
            marks: list[dict[str, Any]] = []
            for item in outlines:
                color = MARK_COLOR if item.get("missing") else SELECT_COLOR
                if item.get("ring"):
                    marks.append(
                        {
                            "ring": shift_ring(item["ring"], offset),
                            "color": color,
                            "width": 3.0,
                        }
                    )
                elif item.get("point"):
                    point = item["point"]
                    marks.append(
                        {
                            "point": [
                                round(float(point[0]) + offset[0], 4),
                                round(float(point[1]) + offset[1], 4),
                            ],
                            "color": color,
                            "width": 2.5,
                        }
                    )
            for number in self.queue.numbers:
                x, y = number["point"]
                marks.append({**number, "point": [round(x + offset[0], 4), round(y + offset[1], 4)]})
            self.preview_view.set_overlay(selection=marks)

    def _marking_boxes(self, markings: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """The markings (those of the selection and of the collected requests) as boxes in the IFC viewer's model frame."""
        if markings is None:
            markings = [item for item in [*self.selection, *self.queue.markings] if item.get("type") == "missing"]
        if not markings:
            return []
        try:
            frame = self.service.view_frame()
        except Exception as error:  # noqa: BLE001 - an unreadable model only hides the marker boxes
            LOGGER.warning("assistant panel: view frame unreadable (%s)", type(error).__name__)
            return []
        offset = frame.get("origin_offset")
        base = -float(offset[2]) if offset is not None else float(frame.get("floor_z") or 0.0)
        half = MARK_HALF_M
        boxes = []
        for item in markings:
            x, y, z = float(item["x"]), float(item["y"]), float(item["z"]) + base
            ring = item.get("ring") or [[x - half, y - half], [x + half, y + half]]
            boxes.append(model_box(ring, z - half, z + half, self.offset, MARK_COLOR))
        return boxes

    def focus_on(self, spot: dict[str, Any]) -> None:
        """Move the shown view to a place of the request list (``RequestQueue.spots``)."""
        x0, y0, x1, y1 = spot["bounds"]
        if self.canvas is not None and not self.canvas.is_deleted:
            self.canvas.focus_on([value * self.units_per_metre for value in spot["bounds"]])
        if self.preview_view is not None and not self.preview_view.is_deleted:
            east, north, _height = self.frame_offset()
            self.preview_view.focus_on([x0 + east, y0 + north, x1 + east, y1 + north])
        if self.viewer is not None and not self.viewer.is_deleted:
            box = self._marking_boxes([{"x": (x0 + x1) / 2, "y": (y0 + y1) / 2, "z": spot["z"], "ring": [[x0, y0], [x1, y1]]}])
            if box:
                self.viewer.focus_on(box[0], spot["global_id"])

    def _candidates(self) -> list[dict[str, Any]]:
        """The elements the assistant asks back about (guided question without a selection)."""
        asked = getattr(self.result, "asked", None) or {}
        if self.busy or not asked.get("candidates"):
            return []
        try:
            return self.service.candidates(asked["candidates"])
        except Exception as error:  # noqa: BLE001 - the question stays readable without the highlight
            LOGGER.warning("assistant panel: candidates unreadable (%s)", type(error).__name__)
            return []

    def preview(self) -> dict[str, list[dict[str, Any]]]:
        if self.service.pending() is None:
            return {key: [] for key in _EMPTY_PREVIEW}
        try:
            return self.service.preview()
        except Exception as error:  # noqa: BLE001
            LOGGER.warning("assistant panel: preview failed (%s)", type(error).__name__)
            return {key: [] for key in _EMPTY_PREVIEW}

    def sync_preview(self) -> None:
        """Colour the pending proposal in both viewers (added green, removed red, moved / modified amber)."""
        preview = self.preview()
        queued = self.queue.marks
        preview = {bucket: [*preview.get(bucket, []), *queued.get(bucket, [])] for bucket in _EMPTY_PREVIEW}
        overlay: list[dict[str, Any]] = []
        highlight: dict[str, str] = {}
        boxes: list[dict[str, Any]] = []
        marks: list[dict[str, Any]] = []  # outdoor DXF preview (LV95)
        factor = self.units_per_metre
        map_offset = (
            self.frame_offset()
            if self.preview_view is not None or self.outdoor
            else [0.0, 0.0, 0.0]
        )
        z_datum = map_offset[
            2
        ]  # outdoor: the domain's heights are LN02, the IFC model is in the local frame
        for bucket in ("added", "removed", "moved"):
            for item in preview.get(bucket, []):
                change = (
                    bucket
                    if bucket != "moved"
                    else ("moved" if item.get("change") == "moved" else "modified")
                )
                color = CHANGE_COLORS[change]
                before_rings, after_rings = (
                    rings_of(item.get("before")),
                    rings_of(item.get("after")),
                )
                overlay.append(
                    {
                        "change": change,
                        "id": item.get("id"),
                        "before": _scale_ring(
                            before_rings[0] if before_rings else None, factor
                        ),
                        "after": _scale_ring(
                            after_rings[0] if after_rings else None, factor
                        ),
                    }
                )
                if bucket == "removed":
                    marks.extend(
                        {
                            "ring": shift_ring(ring, map_offset),
                            "color": color,
                            "fill": 0.25,
                            "dashed": True,
                        }
                        for ring in before_rings
                    )
                elif bucket == "added":
                    marks.extend(
                        {
                            "ring": shift_ring(ring, map_offset),
                            "color": color,
                            "fill": 0.25,
                        }
                        for ring in after_rings
                    )
                else:
                    marks.extend(
                        {
                            "ring": shift_ring(ring, map_offset),
                            "color": color,
                            "dashed": True,
                            "width": 1.5,
                        }
                        for ring in before_rings
                    )
                    marks.extend(
                        {
                            "ring": shift_ring(ring, map_offset),
                            "color": color,
                            "fill": 0.2,
                        }
                        for ring in after_rings
                    )
                global_id = item.get("global_id")
                if bucket != "added" and global_id:
                    highlight[str(global_id)] = color
                ring = item.get("before") if bucket == "removed" else item.get("after")
                z_min, z_max = item.get("z_min"), item.get("z_max")
                wants_box = (
                    bucket != "removed" or not global_id
                )  # removed elements in the model are tinted instead
                if (
                    wants_box
                    and rings_of(ring)
                    and z_min is not None
                    and z_max is not None
                ):
                    boxes.append(
                        model_box(
                            ring,
                            float(z_min) - z_datum,
                            float(z_max) - z_datum,
                            self.offset,
                            color,
                        )
                    )
        left_out: list[str] = []
        for item in queued.get("without", []):  # an applied change is switched off: the state without it
            if item.get("global_id"):
                left_out.append(str(item["global_id"]))
            for ring in rings_of(item.get("after")):
                marks.append({"ring": shift_ring(ring, map_offset), "color": WITHOUT_COLOR, "width": 3.0})
                if item.get("z_min") is not None and item.get("z_max") is not None:
                    box = model_box(ring, float(item["z_min"]) - z_datum, float(item["z_max"]) - z_datum, self.offset, WITHOUT_COLOR)
                    outline = [plan_to_model(point[0], point[1], 0.0, self.offset) for point in ring]
                    boxes.append({**box, "ring": [[x, z] for x, _y, z in outline], "solid": True})
        if self.canvas is not None and not self.canvas.is_deleted:
            self.canvas.set_without(self.queue.without)
            self.canvas.set_preview_overlay(overlay)
        if self.preview_view is not None and not self.preview_view.is_deleted:
            self.preview_view.set_overlay(preview=marks)
        if self.viewer is not None and not self.viewer.is_deleted:
            self.viewer.set_highlight(highlight)
            self.viewer.set_hidden_nodes(left_out)
            self._preview_boxes = boxes
            self.viewer.set_boxes([*boxes, *self._marking_boxes()])

    # ------------------------------------------------------------------------------------------ jobs / locks
    def is_locked(self) -> bool:
        """True while a DXF/IFC job runs or another writer holds the edit history lock (accept / undo disabled)."""
        if self.storing:
            return True
        try:
            if self.jobs_running():
                return True
        except Exception:  # noqa: BLE001
            return True
        try:
            from samcloud.assistant.history import history_locked

            return bool(history_locked(self.service.project, self.level_id))
        except Exception:  # noqa: BLE001
            return False

    def export_text(
        self, running: bool | None = None, status: dict[str, Any] | None = None
    ) -> str:
        """Progress line of the automatic update after accept / undo ("Updating the DXF ... 40 %", "Waiting: ...") or,
        once everything finished, the done line; '' while nothing runs, after a failure or before the first update."""
        job, queue = self.export_state()
        parts = []
        is_running = running if running is not None else self._jobs_running_safe()
        if job is not None and is_running:
            fraction = float((status or {}).get("fraction", 0.0) or 0.0)
            key = _UPDATE_KEYS.get(job) or (
                "assistant.panel.update_env"
                if str(job).startswith(ENV_ACTION_PREFIX)
                else None
            )
            percent = f"{fraction * 100:.0f}"
            parts.append(
                t(key, percent=percent)
                if key
                else t(
                    "assistant.panel.export_running",
                    action=translate_or(f"dxf.action.{job}", job),
                    percent=percent,
                )
            )
        if queue:
            parts.append(
                t(
                    "assistant.panel.export_queued",
                    actions=", ".join(
                        translate_or(f"dxf.action.{a}", a) for a in queue
                    ),
                )
            )
        outcome = self._outcome()
        if not parts and job is None and outcome.get("state") == "done" and not outcome.get("warning"):
            parts.append(
                t(
                    "assistant.panel.update_done"
                    if self.ifc_export
                    else "assistant.panel.update_done_dxf"
                )
            )
        return " · ".join(parts)

    def _outcome(self) -> dict[str, Any]:
        try:
            outcome = self.export_outcome()
        except Exception:  # noqa: BLE001
            return {}
        return outcome if isinstance(outcome, dict) else {}

    def update_jobs(self, running: bool, status: dict[str, Any] | None = None) -> None:
        """Called by the page poll: enable / disable accept and undo, update the export line (in place, no re-render)."""
        self._lock_buttons = [
            button for button in self._lock_buttons if not button.is_deleted
        ]
        self._lock_hints = [label for label in self._lock_hints if not label.is_deleted]
        self._export_labels = [
            label for label in self._export_labels if not label.is_deleted
        ]
        locked = running or self.is_locked()
        if locked != self._locked:
            self._locked = locked
            for button in self._lock_buttons:
                button.set_enabled(not locked)
            for label in self._lock_hints:
                label.set_visibility(locked)
        text = self.export_text(running, status)
        for label in self._export_labels:
            label.set_text(text)
            label.set_visibility(bool(text))

    # ------------------------------------------------------------------------------------------ rendering
    def refresh_all(self) -> None:
        self.render.refresh()

    @ui.refreshable_method
    def chips(self) -> None:
        """Selection chips (the same selection is highlighted in both viewers)."""
        self._chip_row("assistant-chip-")

    def _chip_row(self, prefix: str) -> None:
        with (
            ui.row()
            .classes("items-center gap-2 w-full sam-ai-chips")
            .mark(f"{prefix}row")
        ):
            if not self.selection:
                key = (
                    "assistant.panel.selection_empty_outdoor"
                    if self.outdoor
                    else "assistant.panel.selection_empty"
                )
                ui.label(t(key)).classes("sam-muted text-sm")
                return
            for index, selection in enumerate(self.selection):
                label = self.service.chip_label(selection)
                missing = selection.get("type") == "missing"
                icon = {"point": "place", "missing": "add_location_alt"}.get(str(selection.get("type")), "crop_square")
                ui.chip(
                    label,
                    icon=icon,
                    removable=True,
                    color="purple-10" if missing else "blue-grey-9",
                    text_color="white",
                    on_value_change=lambda event, position=index: self.remove_selection(
                        position
                    )
                    if not event.value
                    else None,
                ).props("dense square").mark(f"{prefix}{index}")
            ui.button(
                t("assistant.panel.clear_selection"),
                icon="backspace",
                on_click=self.clear_selection,
            ).props("flat dense no-caps size=sm").mark(f"{prefix}clear")

    @ui.refreshable_method
    def render(self) -> None:
        """The one chat card of the page (below the DXF or the IFC view)."""
        self._lock_buttons = []
        self._lock_hints = []
        self._export_labels = []
        self._locked = None
        with (
            ui.card()
            .classes("w-full gap-3 sam-ai-card")
            .mark("assistant-panel") as card
        ):
            self._card = card
            card.on("dragover", js_handler="(event) => event.preventDefault()")
            if self.busy and self.awaiting is not None:
                ui.timer(
                    TURN_POLL_S, self.poll_turn
                )  # picks up a turn this panel did not start (rebuilt meanwhile)
            self._header()
            with ui.row().classes("w-full gap-5 items-start"):  # wraps on a narrow page
                with ui.column().classes("gap-3").style("flex:1 1 420px;min-width:0"):
                    self._chat_box()
                    self._answer_box()
                    self._update_box()
                    self._question_box()
                    self.queue.render()
                with ui.column().classes("gap-2").style("flex:0 1 360px;min-width:0"):
                    self._history_box()
        self.update_jobs(self._jobs_running_safe())

    def _update_box(self) -> None:
        """State of the automatic DXF / IFC update after accept / undo: progress (updated in place by the page poll),
        the done line, a note when the exported plan itself is stale, and the error with a retry button."""
        export = (
            ui.label(self.export_text())
            .classes("text-sm")
            .style("color:var(--sam-accent)")
            .mark("assistant-export-status")
        )
        export.set_visibility(bool(export.text))
        self._export_labels.append(export)
        outcome = self._outcome()
        job, queue = self.export_state()
        if job is not None or queue:
            return
        if outcome.get("state") == "done" and outcome.get("plan_stale"):
            ui.label(t("assistant.panel.update_plan_stale")).classes(
                "sam-muted text-xs"
            ).mark("assistant-export-plan-stale")
        if outcome.get("state") == "done" and outcome.get("warning"):
            with ui.column().classes("gap-1 w-full sam-dxf-banner is-warning").mark("assistant-export-warning"):
                ui.label(str(outcome["warning"])).classes("text-sm").style("white-space:pre-wrap")
                ui.label(t("assistant.panel.update_kept")).classes("text-xs")
        if outcome.get("state") == "failed":
            with (
                ui.column()
                .classes("gap-1 w-full sam-dxf-banner is-error")
                .mark("assistant-export-error")
            ):
                ui.label(
                    str(
                        outcome.get("error")
                        or t("assistant.panel.update_failed_generic")
                    )
                ).classes("text-sm").style("white-space:pre-wrap")
                ui.label(t("assistant.panel.update_kept")).classes("text-xs")
                retry = (
                    ui.button(
                        t("assistant.panel.update_retry"),
                        icon="refresh",
                        on_click=self.retry_exports,
                    )
                    .props("unelevated dense no-caps color=primary")
                    .classes("self-start")
                    .mark("assistant-export-retry")
                )
                self._lock_buttons.append(retry)

    def _jobs_running_safe(self) -> bool:
        try:
            return bool(self.jobs_running())
        except Exception:  # noqa: BLE001
            return False

    def _header(self) -> None:
        with ui.row().classes("items-center gap-3 w-full no-wrap"):
            ui.icon("smart_toy").classes("text-2xl").style("color:var(--sam-accent)")
            ui.label(t("assistant.panel.title")).classes("sam-section-title")
            model_line = self._model_line()
            if model_line:
                ui.label(model_line).classes("sam-muted text-sm").mark(
                    "assistant-model"
                )
            ui.element("div").style("flex:1")
            ui.button(
                t("assistant.panel.choose_model"),
                icon="tune",
                on_click=self._open_model_picker,
            ).props("flat dense no-caps").mark("assistant-choose-model")
            ui.button(
                t("assistant.panel.clear_chat"),
                icon="delete_sweep",
                on_click=self.clear_chat,
            ).props("flat dense no-caps").mark("assistant-clear-chat")
        if self.outdoor:
            ui.label(t("assistant.panel.outdoor_scope")).classes(
                "sam-muted text-xs"
            ).mark("assistant-outdoor-scope")
        if self.full_control():
            ui.label(t("assistant.panel.full_mode")).classes("sam-muted text-xs").mark(
                "assistant-full-mode"
            )

    def full_control(self) -> bool:
        """True when the next question runs with full control (changes applied directly after a passed QA)."""
        try:
            return str(getattr(self.service, "tool_tier", "elements")) == "full"
        except Exception:  # noqa: BLE001 - unreadable settings = proposal mode
            return False

    def _model_line(self) -> str:
        from samcloud.assistant.settings import load_settings, normalize_effort

        try:
            from samcloud.dxf.ai_review import resolve_settings

            settings = resolve_settings(project_dir=self.service.project)
        except Exception:  # noqa: BLE001 - unreadable project: fall back to the global settings
            settings = None
        if settings is None:
            settings = load_settings()
        provider = translate_or(
            f"assistant.settings.provider.{settings.provider}", settings.provider
        )
        from samcloud.assistant.settings import model_label

        model = model_label(settings.provider, settings.model)
        line = (
            t("assistant.panel.model_line", provider=provider, model=model)
            if model
            else provider
        )
        effort = normalize_effort(getattr(settings, "effort", ""))
        if effort:
            label = translate_or(f"assistant.settings.effort_values.{effort}", effort)
            line = f"{line} · {t('assistant.panel.model_line_effort', effort=label)}"
        return line

    def _open_model_picker(self) -> None:
        """Open the per-project AI model dialog (provider / model / effort / photos / apply mode)."""
        try:
            from samcloud.app.components.model_picker import open_model_picker

            open_model_picker(self.service.project, on_saved=self._model_changed)
        except Exception as error:  # noqa: BLE001 - never break the chat card
            LOGGER.warning(
                "assistant panel: model picker failed (%s)", type(error).__name__
            )
            ui.notify(t("assistant.panel.model_picker_failed"), type="negative")

    def _model_changed(self) -> None:
        """The project's AI model changed: show the new provider / model / effort in the header."""
        self.photos_seen = None
        if self.photos:
            background_tasks.create(self._recheck_photos(), name="assistant-photo-check")
        self.render.refresh()

    async def _recheck_photos(self) -> None:
        await self._check_photos_seen()
        self.photo_row.refresh()

    def _chat_box(self) -> None:
        try:
            messages = self.service.chat()[-CHAT_LIMIT:]
        except Exception as error:  # noqa: BLE001
            LOGGER.warning(
                "assistant panel: chat unreadable (%s)", type(error).__name__
            )
            messages = []
        pending = self.service.pending() is not None
        with ui.element("div").classes("sam-ai-chat w-full").mark("assistant-chat"), ui.element("div"):
            if not messages:
                ui.label(t("assistant.panel.chat_empty")).classes("sam-muted text-sm")
            for position, message in enumerate(messages):
                user = message.get("role") == "user"
                with ui.element("div").classes(
                    f"sam-ai-msg {'is-user' if user else 'is-assistant'}"
                ):
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.label(
                            t("assistant.panel.you")
                            if user
                            else t("assistant.panel.assistant")
                        ).classes("sam-ai-who")
                        if (
                            pending and not user and position == len(messages) - 1
                        ):  # the reply that made the proposal
                            ui.label(t("assistant.panel.pending_badge")).classes(
                                "sam-ai-badge is-modified"
                            ).mark("assistant-pending-chat")
                    ui.label(str(message.get("text") or ""))
                    meta = message.get("meta") or {}
                    if user and meta.get("selection"):
                        ui.label(
                            ", ".join(str(item) for item in meta["selection"])
                        ).classes("sam-ai-detail")
                    if user and meta.get("photos"):
                        with ui.row().classes("gap-1").mark("assistant-chat-photos"):
                            for index, photo_id in enumerate(meta["photos"]):
                                ui.element("img").props(
                                    f'src="{_thumb(self.service.project, photo_id)}" '
                                    f'alt="{t("assistant.photo.alt", index=index + 1)}"'
                                ).classes("sam-ai-thumb")

    def _last_chat_text(self) -> str | None:
        """Text of the last chat message (the reply is not repeated in the answer box when the chat shows it)."""
        try:
            messages = self.service.chat()
        except Exception:  # noqa: BLE001
            return None
        return str(messages[-1].get("text") or "") if messages else None

    def _legend(self) -> None:
        with ui.row().classes("items-center gap-3"):
            for key, color in (
                ("legend_added", CHANGE_COLORS["added"]),
                ("legend_removed", CHANGE_COLORS["removed"]),
                ("legend_moved", CHANGE_COLORS["moved"]),
            ):
                with ui.row().classes("items-center gap-1 no-wrap"):
                    ui.element("span").classes("sam-ai-dot").style(
                        f"background:{color}"
                    )
                    ui.label(t(f"assistant.panel.{key}")).classes("sam-muted text-xs")

    def _answer_box(self) -> None:
        result = self.result
        pending = self.service.pending()
        if self.busy:
            turn = _TURNS.get(self.key)
            progress = turn.progress if turn is not None else None
            with ui.column().classes("gap-1 w-full").mark("assistant-busy"):
                with ui.row().classes("items-center gap-2"):
                    ui.spinner(size="md")
                    ui.label(t("assistant.panel.thinking")).classes("sam-muted")
                self._activity_label = ui.label(activity_line(progress)).classes("sam-ai-detail").mark(
                    "assistant-activity"
                )
            return
        self._activity_label = None
        if self.accept_notes:
            with ui.column().classes("gap-1 w-full").mark("assistant-accept-notes"):
                for note in self.accept_notes:
                    ui.label(note).classes("sam-dxf-banner is-info w-full text-sm")
        if result is None and pending is None:
            return
        shown = result if result is not None else pending
        with ui.column().classes("sam-ai-box w-full gap-2").mark("assistant-answer"):
            if pending is not None and shown is pending:
                ui.label(t("assistant.panel.pending_badge")).classes(
                    "sam-ai-badge is-modified self-start"
                ).mark("assistant-pending")
            if (
                shown.reply
                and not shown.error
                and shown.reply != self._last_chat_text()
            ):
                ui.label(str(shown.reply)).classes("text-sm").style(
                    "white-space:pre-wrap"
                ).mark("assistant-reply")
            notes = [str(note) for note in (getattr(shown, "notes", None) or [])]
            if getattr(shown, "retried_fresh", False):
                # the question was asked again in a fresh chat context (the agent puts that note first)
                fresh = notes.pop(0) if notes else t("assistant.agent.retried_fresh")
                ui.label(fresh).classes("text-xs sam-dxf-banner is-info").mark(
                    "assistant-retried-fresh"
                )
            if shown.error:
                with (
                    ui.column()
                    .classes("gap-0 w-full sam-dxf-banner is-error")
                    .mark("assistant-error")
                ):
                    ui.label(error_title(shown.error_kind)).classes("text-sm").style(
                        "font-weight:600"
                    )
                    ui.label(str(shown.error)).classes("text-sm").style(
                        "white-space:pre-wrap"
                    )
            self._asked_box()
            auto = getattr(shown, "auto", None)
            if isinstance(auto, dict) and auto.get("text"):
                # apply mode "Auto": what was decided and why, with the measured numbers
                level = "is-info" if auto.get("applied") else "is-warning"
                ui.label(str(auto["text"])).classes(
                    f"text-sm sam-dxf-banner {level} w-full"
                ).style("white-space:pre-wrap").mark("assistant-auto")
            if shown.summary and pending is not None and shown is pending:
                with ui.row().classes("items-center gap-3 w-full"):
                    ui.label(t("assistant.panel.proposal")).classes("sam-ai-section")
                    ui.label(
                        t("assistant.panel.changes_count", count=len(shown.summary))
                    ).classes("text-sm")
                    ui.element("div").style("flex:1")
                    self._legend()
                with ui.column().classes("gap-0 w-full").mark("assistant-summary"):
                    for entry in shown.summary:
                        change = str(entry.get("change") or "modified")
                        with ui.element("div").classes("sam-ai-change"):
                            ui.label(
                                translate_or(f"assistant.panel.change.{change}", change)
                            ).classes(f"sam-ai-badge is-{change}")
                            ui.label(change_title(entry)).style("flex:none")
                            details = change_details(entry)
                            if details:
                                ui.label(" · ".join(details)).classes("sam-ai-detail")
            if getattr(shown, "applied", False) and shown.summary and pending is None:
                self._applied_box(shown)
            elif (
                pending is None
                and not self._candidates()
                and getattr(shown, "proposal", None) is None
                and not shown.error
            ):
                # a finished turn without a proposal: say plainly that nothing changed (even if the reply claims it)
                with (
                    ui.column()
                    .classes("gap-0 w-full sam-dxf-banner is-info")
                    .mark("assistant-no-proposal")
                ):
                    ui.label(t("assistant.panel.no_proposal")).classes("text-sm")
                    if claims_change(shown.reply):
                        ui.label(t("assistant.panel.no_proposal_claim")).classes(
                            "text-sm"
                        ).style("font-weight:600").mark("assistant-no-proposal-claim")
            for note in notes:
                ui.label(note).classes("sam-muted text-xs")
            usage = usage_text(shown)
            if usage:
                ui.label(usage).classes("sam-muted text-xs").mark("assistant-usage")
            if shown.asks_manual and not self.manual_dismissed and not shown.error:
                with (
                    ui.row()
                    .classes("items-center gap-2 w-full")
                    .mark("assistant-manual")
                ):
                    ui.label(t("assistant.panel.manual_question")).classes("text-sm")
                    ui.button(
                        t("assistant.panel.manual_yes"),
                        icon="add_location_alt",
                        on_click=self.manual_yes,
                    ).props("unelevated dense no-caps color=primary").mark(
                        "assistant-manual-yes"
                    )
                    ui.button(
                        t("assistant.panel.manual_no"), on_click=self.manual_no
                    ).props("flat dense no-caps").mark("assistant-manual-no")
            if pending is not None:
                with ui.row().classes("items-center gap-2 w-full"):
                    accept = (
                        ui.button(
                            t("assistant.panel.accept"),
                            icon="check",
                            on_click=self.accept_clicked,
                        )
                        .props("unelevated no-caps color=positive")
                        .mark("assistant-accept")
                    )
                    ui.button(
                        t("assistant.panel.discard"),
                        icon="close",
                        on_click=self.discard_clicked,
                    ).props("flat no-caps color=negative").mark("assistant-discard")
                    self._lock_buttons.append(accept)
                    hint = (
                        ui.label(t("assistant.panel.locked_hint"))
                        .classes("sam-muted text-xs")
                        .mark("assistant-locked")
                    )
                    hint.set_visibility(False)
                    self._lock_hints.append(hint)

    def _applied_box(self, shown: Any) -> None:
        """Full control: the change was applied right away -- one "Applied -- Undo" line with the changed elements."""
        edit_id = str(getattr(shown, "edit_id", "") or "")
        with (
            ui.column()
            .classes("gap-1 w-full sam-dxf-banner is-info")
            .mark("assistant-applied")
        ):
            with ui.row().classes("items-center gap-2 w-full no-wrap"):
                ui.label(t("assistant.panel.applied_title")).classes(
                    "sam-ai-badge is-active"
                )
                ui.label(
                    t(
                        "assistant.panel.applied_line",
                        count=len(shown.summary),
                        id=edit_id,
                    )
                ).classes("text-sm")
                ui.element("div").style("flex:1")
                if edit_id and self._edit_active(edit_id):
                    button = (
                        ui.button(
                            t("assistant.panel.applied_undo"),
                            icon="undo",
                            on_click=lambda _event=None: self.undo_applied(edit_id),
                        )
                        .props("flat dense no-caps color=warning")
                        .mark("assistant-applied-undo")
                    )
                    self._lock_buttons.append(button)
            with ui.column().classes("gap-0 w-full").mark("assistant-applied-summary"):
                for entry in shown.summary[:12]:
                    change = str(entry.get("change") or "modified")
                    with ui.element("div").classes("sam-ai-change"):
                        ui.label(
                            translate_or(f"assistant.panel.change.{change}", change)
                        ).classes(f"sam-ai-badge is-{change}")
                        ui.label(change_title(entry)).style("flex:none")
                if len(shown.summary) > 12:
                    ui.label(
                        t("assistant.panel.summary_more", count=len(shown.summary) - 12)
                    ).classes("sam-muted text-xs")
            record = self._edit_record(edit_id) if edit_id else None
            if record is not None:
                self._feedback_row(record, prefix="assistant-applied")

    def _edit_record(self, edit_id: str) -> dict[str, Any] | None:
        try:
            return next(
                (edit for edit in self.service.edits() if str(edit.get("id")) == edit_id),
                None,
            )
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _feedback_value(record: dict[str, Any]) -> str:
        feedback = record.get("feedback")
        return str(feedback.get("value") or "") if isinstance(feedback, dict) else ""

    def _feedback_row(self, record: dict[str, Any], *, prefix: str) -> None:
        """ "Better / not better" of an applied chat change: the buttons while the change is active and has no verdict
        yet, else the verdict badge."""
        edit_id = str(record.get("id") or "")
        value = self._feedback_value(record)
        if value:
            ui.label(t(f"assistant.feedback.badge_{value}")).classes(
                "sam-ai-badge " + ("is-active" if value == "better" else "is-undone")
            ).mark(f"{prefix}-verdict-{value}")
            return
        if record.get("status") != "active" or record.get("source"):
            return  # only the user's own chat changes (the automatic review / tournament have their own guards)
        with ui.row().classes("items-center gap-2 w-full").mark(f"{prefix}-feedback"):
            ui.label(t("assistant.feedback.question")).classes("sam-muted text-xs")
            better = (
                ui.button(
                    t("assistant.feedback.better"),
                    icon="thumb_up",
                    on_click=lambda _event=None: self.feedback_clicked(edit_id, True),
                )
                .props("flat dense no-caps size=sm color=positive")
                .mark(f"{prefix}-feedback-better")
            )
            worse = (
                ui.button(
                    t("assistant.feedback.not_better"),
                    icon="thumb_down",
                    on_click=lambda _event=None: self.feedback_clicked(edit_id, False),
                )
                .props("flat dense no-caps size=sm color=negative")
                .mark(f"{prefix}-feedback-not-better")
            )
            self._lock_buttons.extend([better, worse])

    async def _store(self, action: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, Exception | None]:
        """(result, error) of a change of the plan, made in a worker thread with accept / undo locked meanwhile."""
        self.storing = True
        self.update_jobs(self._jobs_running_safe())
        try:
            return await run.io_bound(action, *args, **kwargs), None
        except Exception as error:  # noqa: BLE001 - shown as a message, never a stack trace in the UI
            LOGGER.info("assistant panel: change refused (%s)", type(error).__name__)
            return None, error
        finally:
            self.storing = False

    async def feedback_clicked(self, edit_id: str, better: bool) -> None:
        """ "Better": the change stays and the AI learns it helped; "not better": the change is undone (exports run
        again) and the AI learns not to repeat it."""
        if self.is_locked():
            ui.notify(t("assistant.panel.locked_hint"), type="warning")
            return
        outcome, error = await self._store(self.service.feedback, edit_id, better)
        with self._context():
            if error is not None:
                self.queue._notify(_change_error(error))
            elif (outcome or {}).get("undone"):
                self.result = None
                self.accept_notes = []
                self._after_plan_change()
                self.queue._notify(t("assistant.feedback.saved_not_better", id=edit_id), "positive")
                self.request_exports()
            else:
                self.queue._notify(t("assistant.feedback.saved_better", id=edit_id), "positive")
            self.refresh_all()

    def _edit_active(self, edit_id: str) -> bool:
        try:
            return any(
                str(edit.get("id")) == edit_id and edit.get("status") == "active"
                for edit in self.service.edits()
            )
        except Exception:  # noqa: BLE001
            return False

    async def undo_applied(self, edit_id: str) -> None:
        """Undo of a directly applied change (same confirmation rules as the change list)."""
        record = None
        try:
            record = next(
                (
                    edit
                    for edit in self.service.edits()
                    if str(edit.get("id")) == edit_id
                ),
                None,
            )
        except Exception:  # noqa: BLE001
            record = None
        await self.undo_clicked(record or {"id": edit_id, "summary": []})

    # ------------------------------------------------------------------------------------------ question
    def _question_box(self) -> None:
        """Selection, own photos and the text of the next question; numbered steps while "Adjust" is open."""
        with ui.row().classes("items-center gap-2 w-full"):
            ui.button(
                t("assistant.adjust.close" if self.guided else "assistant.adjust.open"),
                icon="close" if self.guided else "auto_fix_high",
                on_click=lambda _event=None: self.set_guided(not self.guided),
            ).props(f"no-caps dense {'flat' if self.guided else 'unelevated color=primary'}").mark("assistant-adjust")
            if not self.guided:
                ui.label(t("assistant.adjust.hint")).classes("sam-muted text-xs")
        self._upload_field()
        step = "gap-2 w-full sam-ai-step" if self.guided else "gap-3 w-full"
        with ui.column().classes(step):
            if self.guided:
                ui.label(t("assistant.adjust.step_goal")).classes("sam-ai-section")
                ui.radio(
                    {key: t(f"assistant.adjust.goal.{key}") for key in ("element", "missing", "nothing")},
                    value=self.goal,
                    on_change=lambda event: self.set_goal(str(event.value)),
                ).props("dense").mark("assistant-goal")
            else:
                ui.label(t("assistant.panel.selection")).classes("sam-ai-section")
            self.mark_row()
            self.chips()
        if not self.guided:
            self.photo_row()
            with ui.row().classes("w-full items-end gap-2"):
                self._text_field()
                self._send_button()
                self.queue.add_button()
            ui.label(t("assistant.panel.input_hint")).classes("sam-muted text-xs")
            return
        with ui.column().classes(step):
            ui.label(t("assistant.adjust.step_text")).classes("sam-ai-section")
            with ui.row().classes("w-full"):
                self._text_field()
            ui.label(t("assistant.panel.input_hint")).classes("sam-muted text-xs")
        with ui.column().classes(step):
            ui.label(t("assistant.adjust.step_photo")).classes("sam-ai-section")
            self.photo_row()
        with ui.column().classes(step):
            ui.label(t("assistant.adjust.step_send")).classes("sam-ai-section")
            with ui.row().classes("items-center gap-2"):
                self._send_button()
                self.queue.add_button()

    def _upload_field(self) -> None:
        """The hidden upload field behind the button, drag & drop on the card and paste in the text field."""
        from samcloud.assistant.user_photos import MAX_BYTES, SUFFIXES

        self._upload = (
            ui.upload(
                multiple=True,
                auto_upload=True,
                max_file_size=MAX_BYTES,
                on_upload=self.photo_uploaded,
                on_rejected=lambda _event: ui.notify(
                    t("assistant.photo.rejected", mb=MAX_BYTES // (1024 * 1024)), type="warning"
                ),
            )
            .props(f'accept="{",".join((*SUFFIXES, ".heic", ".heif"))}"')
            .classes("hidden")
            .mark("assistant-photo-upload")
        )
        self._card.on("drop", js_handler=_FILES_JS % ("dataTransfer", self._upload.id))

    def set_guided(self, active: bool) -> None:
        self.guided = active
        if active:
            self.goal = "missing" if self.mark_mode else "element"
        else:
            self.set_mark_mode(False)
        self.render.refresh()

    def set_goal(self, goal: str) -> None:
        """Step 1: change an element (click it), add something missing (mark the place) or just describe it."""
        self.goal = goal
        self.set_mark_mode(goal == "missing")

    @ui.refreshable_method
    def mark_row(self) -> None:
        """Select elements / mark something missing, with the optional kind of what is missing."""
        from samcloud.assistant.markings import KINDS, MAX_WHAT, kind_label

        with ui.row().classes("items-center gap-2 w-full"):
            if not self.guided:
                ui.toggle(
                    {False: t("assistant.marking.mode_select"), True: t("assistant.marking.mode_missing")},
                    value=self.mark_mode,
                    on_change=lambda event: self.set_mark_mode(bool(event.value)),
                ).props("dense no-caps unelevated").mark("assistant-mark-mode")
            if self.mark_mode:
                ui.select(
                    {None: t("assistant.marking.any"), **{kind: kind_label(kind, current_language()) for kind in KINDS}},
                    value=self.mark_kind,
                    label=t("assistant.marking.kind_label"),
                    on_change=lambda event: setattr(self, "mark_kind", event.value),
                ).props("dense outlined options-dense").classes("w-44").mark("assistant-mark-kind")
                ui.input(
                    t("assistant.marking.what"),
                    value=self.mark_what,
                    on_change=lambda event: setattr(self, "mark_what", str(event.value or "")),
                ).props(f"dense outlined maxlength={MAX_WHAT}").classes("w-44").mark("assistant-mark-what")
        if self.mark_mode:
            has_plan = self.canvas is not None and not self.canvas.is_deleted
            ui.label(t("assistant.marking.hint_plan" if has_plan else "assistant.marking.hint")).classes(
                "sam-muted text-xs"
            ).mark("assistant-mark-hint")

    @ui.refreshable_method
    def photo_row(self) -> None:
        """Own photos of the next question: button, drag & drop or paste; photos of the project that see the place."""
        from samcloud.assistant.user_photos import MAX_PHOTOS

        with ui.row().classes("items-center gap-2 w-full"):
            ui.button(
                t("assistant.photo.attach"), icon="add_a_photo", on_click=lambda: self._upload.run_method("pickFiles")
            ).props("flat dense no-caps").mark("assistant-photo-attach").set_enabled(
                not self.busy and len(self.photos) < MAX_PHOTOS
            )
            if self.selection:
                ui.button(
                    t("assistant.photo.project"), icon="photo_library", on_click=self.choose_project_photo
                ).props("flat dense no-caps").mark("assistant-photo-project")
            ui.label(t("assistant.photo.hint", count=MAX_PHOTOS)).classes("sam-muted text-xs")
        if not self.photos:
            return
        with ui.row().classes("items-start gap-2 w-full").mark("assistant-photos"):
            for index, photo in enumerate(self.photos):
                with ui.column().classes("gap-0 items-center"):
                    ui.element("img").props(f'src="{photo["thumb"]}" alt="{t("assistant.photo.alt", index=index + 1)}"').classes(
                        "sam-ai-thumb"
                    )
                    ui.button(
                        icon="close", on_click=lambda _event=None, position=index: self.remove_photo(position)
                    ).props(f'flat dense round size=sm aria-label="{t("assistant.photo.remove", index=index + 1)}"').mark(
                        f"assistant-photo-remove-{index}"
                    )
        ui.label(
            t("assistant.photo.privacy_cloud" if self.service.photos_leave_computer() else "assistant.photo.privacy_local")
        ).classes("sam-muted text-xs").mark("assistant-photo-privacy")
        if self.photos_seen is False:
            ui.label(t("assistant.photo.model_blind")).classes("sam-dxf-banner is-warning w-full text-sm").props(
                "role=status"
            ).mark("assistant-photo-blind")

    async def photo_uploaded(self, event: Any) -> None:
        await self.attach_photo(await event.file.read())

    async def attach_photo(self, data: bytes, view: dict[str, Any] | None = None) -> None:
        """Store a photo and attach it to the next question; the first one asks whether the model sees photos.
        ``view``: name and distance of a project photo (its camera is known)."""
        from samcloud.assistant.user_photos import MAX_PHOTOS, PhotoError

        if len(self.photos) >= MAX_PHOTOS:
            ui.notify(t("assistant.photo.too_many", count=MAX_PHOTOS), type="warning")
            return
        try:
            photo_id = await run.io_bound(self.service.add_photo, data)
        except PhotoError as error:
            ui.notify(t(error.key, **error.params), type="warning")
            return
        except OSError as error:
            ui.notify(str(error), type="negative")
            return
        if len(self.photos) >= MAX_PHOTOS:  # several files at once
            await run.io_bound(self.service.remove_photo, photo_id)
            return
        self.photos = [*self.photos, {"id": photo_id, "thumb": _thumb(self.service.project, photo_id), "view": view}]
        self._keep()
        if self.photos_seen is None:
            await self._check_photos_seen()
        self.photo_row.refresh()

    async def _remove_unsent_photos(self) -> None:
        """Photos attached in an earlier visit and never sent; those still attached in any storey's chat stay."""
        keep = {photo["id"] for state in _KEPT.values() for photo in state.get("photos") or []}
        await run.io_bound(self.service.remove_unsent_photos, keep)

    async def _check_photos_seen(self) -> None:
        try:
            self.photos_seen = await run.io_bound(self.service.photos_seen)
        except Exception as error:  # noqa: BLE001 - provider not reachable: the answer then says whether photos were used
            LOGGER.info("assistant panel: model capabilities unknown (%s)", type(error).__name__)
            self.photos_seen = None

    async def remove_photo(self, index: int) -> None:
        if index >= len(self.photos):
            return  # second click of a double click
        removed = self.photos[index]
        self.photos = [photo for position, photo in enumerate(self.photos) if position != index]
        self._keep()
        self.photo_row.refresh()
        if not self.busy:  # a running question may be about to use the file
            await run.io_bound(self.service.remove_photo, removed["id"])

    async def choose_project_photo(self) -> None:
        """Offer the project photos that see the selected place (a marking first); a click attaches one."""
        import base64

        place = next((item for item in reversed(self.selection) if item.get("type") == "missing"), None) or (
            self.selection[-1] if self.selection else None
        )
        if place is None:
            return
        with ui.dialog() as dialog, ui.card().classes("gap-3").style("max-width:760px").mark("assistant-project-photos"):
            ui.label(t("assistant.photo.project_title", place=self.service.chip_label(place))).classes("sam-section-title")
            box = ui.row().classes("gap-2 w-full")
            with box:
                ui.spinner(size="md")
            ui.button(t("assistant.panel.confirm_cancel"), on_click=dialog.close).props("flat no-caps")
        dialog.open()
        try:
            found = await run.io_bound(self.service.place_photos, place)
        except Exception as error:  # noqa: BLE001 - photos are optional
            LOGGER.warning("assistant panel: project photos failed (%s)", type(error).__name__)
            found = []

        async def choose(photo: dict[str, Any]) -> None:
            if not dialog.value:
                return  # second click of a double click
            dialog.close()
            await self.attach_photo(photo["jpeg"], {key: photo.get(key) for key in ("view", "distance_m")})

        if box.is_deleted:
            return
        box.clear()
        with box:
            if not found:
                ui.label(t("assistant.photo.project_none")).classes("sam-muted text-sm")
            for index, photo in enumerate(found):
                source = "data:image/jpeg;base64," + base64.b64encode(photo["jpeg"]).decode("ascii")
                with (
                    ui.button(on_click=lambda _event=None, chosen=photo: choose(chosen))
                    .props(f'flat aria-label="{t("assistant.photo.use", index=index + 1)}"')
                    .classes("sam-ai-pick")
                    .mark(f"assistant-project-photo-{index}")
                ):
                    ui.element("img").props(f'src="{source}" alt=""').style(
                        "width:220px;height:165px;object-fit:cover;border-radius:6px"
                    )

    def _asked_box(self) -> None:
        """The assistant asks back which element is meant: one button per highlighted candidate."""
        candidates = self._candidates()
        if not candidates:
            return
        with ui.column().classes("gap-2 w-full sam-dxf-banner is-info").mark("assistant-asked"):
            ui.label(str(self.result.asked.get("question") or t("assistant.adjust.which"))).classes("text-sm")
            with ui.row().classes("gap-2 w-full"):
                for index, candidate in enumerate(candidates):
                    ui.button(
                        self.service.chip_label(candidate),
                        on_click=lambda _event=None, item=candidate: self.choose_candidate(item),
                    ).props("outline dense no-caps").mark(f"assistant-candidate-{index}")

    async def choose_candidate(self, candidate: dict[str, Any]) -> None:
        self.selection = [candidate, *(item for item in self.selection if item.get("type") == "missing")]
        self.result = None
        self.selection_changed()
        extra = {key: value for key, value in self.last_extra.items() if key != "locate"}
        await self.send(self.last_prompt, list(self.selection), extra=extra)

    def _text_field(self) -> None:
        area = (
            ui.textarea(
                t("assistant.panel.input_label"),
                placeholder=t("assistant.panel.input_placeholder"),
                value=self.draft,
                on_change=lambda event: self._set_draft(event.value),
            )
            .props("outlined dense autogrow rows=2")
            .style("flex:1 1 240px")
            .mark("assistant-input")
        )  # stays usable while the assistant works: the next request can already be collected
        self.text_area = area
        area.on("keydown.enter.exact.prevent", lambda _event: self.send_clicked())
        area.on("paste", js_handler=_FILES_JS % ("clipboardData", self._upload.id))

    def _send_button(self) -> None:
        button = (
            ui.button(
                t("assistant.panel.send"),
                icon="send",
                on_click=lambda _event=None: self.send_clicked(),
            )
            .props("unelevated no-caps color=primary")
            .mark("assistant-send")
        )
        button.set_enabled(not self.busy)

    def _set_draft(self, value: Any) -> None:
        self.draft = str(value or "")
        self._keep()

    def _history_box(self) -> None:
        ui.label(t("assistant.panel.history_title")).classes("sam-ai-section")
        for message in self._pipeline_errors():
            ui.label(message).classes("sam-dxf-banner is-warning w-full text-xs").mark(
                "assistant-pipeline-error"
            )
        try:
            edits = list(reversed(self.service.edits()))
        except Exception as error:  # noqa: BLE001
            LOGGER.warning(
                "assistant panel: edits unreadable (%s)", type(error).__name__
            )
            edits = []
        with (
            ui.column().classes("gap-0 w-full sam-ai-history").mark("assistant-history")
        ):
            if not edits:
                ui.label(t("assistant.panel.history_empty")).classes(
                    "sam-muted text-sm"
                )
            for edit in edits:
                self._edit_row(edit)
        self._wishes_box()

    def _wishes_box(self) -> None:
        """ "Was du verbessert haben wolltest": the lessons from the wishes the user accepted in this chat (all projects
        of this kind), with date, rule, example and how often each helped since; switch off / remove per lesson."""
        try:
            from samcloud.app.components.assistant_knowledge import (
                render_wishes,
                wishes_count,
            )

            kind = "outdoor" if self.outdoor else "indoor"
            count = wishes_count(kind)
            with (
                ui.expansion(
                    t("ai_review.knowledge.wishes_count", count=count),
                    icon="rule",
                    value=False,
                )
                .classes("w-full text-sm")
                .mark("assistant-wishes")
            ):
                render_wishes(kind, prefix="assistant-panel-wish")
        except Exception as error:  # noqa: BLE001 - the list is optional, the chat must render
            LOGGER.info(
                "assistant panel: wishes list unavailable (%s)", type(error).__name__
            )

    def _edit_row(self, edit: dict[str, Any]) -> None:
        edit_id = str(edit.get("id") or "")
        status = str(edit.get("status") or "active")
        summary = list(edit.get("summary") or [])
        with (
            ui.column()
            .classes("gap-1 w-full sam-ai-edit")
            .mark(f"assistant-edit-{edit_id}")
        ):
            with ui.row().classes("items-center gap-2 w-full no-wrap"):
                ui.label(
                    translate_or(f"assistant.panel.status.{status}", status)
                ).classes(f"sam-ai-badge is-{status}")
                ui.label(edit_id).classes("text-sm").style("font-weight:600")
                ui.label(
                    t("assistant.panel.changes_count", count=len(summary))
                ).classes("sam-muted text-xs")
                ui.element("div").style("flex:1")
                if status in ("active", "stale"):
                    label = (
                        t("assistant.panel.undo")
                        if status == "active"
                        else t("assistant.panel.remove_stale")
                    )
                    button = (
                        ui.button(
                            label,
                            icon="undo" if status == "active" else "delete_outline",
                            on_click=lambda _event=None, record=edit: self.undo_clicked(
                                record
                            ),
                        )
                        .props("flat dense no-caps size=sm")
                        .mark(f"assistant-undo-{edit_id}")
                    )
                    self._lock_buttons.append(button)
            if edit.get("user_specified"):
                ui.label(t("assistant.marking.user_specified")).classes("sam-ai-badge").style(
                    f"color:{MARK_COLOR};border:1px solid {MARK_COLOR}"
                ).mark(f"assistant-user-specified-{edit_id}")
            # the stored changes carry the before / after snapshots (labels, values); the summary only ids and kinds
            changes = [
                change
                for change in edit.get("changes") or []
                if isinstance(change, dict)
            ] or summary
            items = ", ".join(_history_item(change) for change in changes[:4])
            if len(changes) > 4:
                items += " " + t("assistant.panel.summary_more", count=len(changes) - 4)
            if items:
                ui.label(items).classes("sam-ai-detail")
            if edit.get("prompt"):
                prompt = str(edit["prompt"])
                ui.label(f"„{prompt[:140]}{'…' if len(prompt) > 140 else ''}“").classes(
                    "sam-muted text-xs"
                ).style("font-style:italic")
            auto = edit.get("auto")
            if isinstance(auto, dict) and auto.get("text"):
                ui.label(str(auto["text"])).classes("sam-muted text-xs").mark(
                    f"assistant-edit-auto-{edit_id}"
                )
            self._feedback_row(edit, prefix=f"assistant-edit-{edit_id}")
            left_out = edit.get("refused_ops") if status == "active" else None
            if status == "stale" or left_out:
                reason = " ".join(str(item.get("reason") or "") for item in left_out) if left_out else str(edit.get("stale_reason") or "")
                ui.label(t("assistant.panel.stale_reason", reason=reason)).classes(
                    "text-xs"
                ).style("color:#ffb74d").mark(f"assistant-stale-{edit_id}")

    def _pipeline_errors(self) -> list[str]:
        """Steps of the last pipeline / export runs whose edits could not be re-applied (pipeline_report.json)."""
        try:
            from samcloud.assistant.paths import assistant_dir

            path = (
                assistant_dir(self.service.project, self.level_id)
                / "pipeline_report.json"
            )
            if not path.is_file():
                return []
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        messages = []
        for step, info in report.items() if isinstance(report, dict) else []:
            if isinstance(info, dict) and info.get("error"):
                messages.append(
                    t(
                        "assistant.panel.pipeline_error",
                        step=str(step),
                        error=str(info["error"])[:200],
                    )
                )
        return messages

    # ------------------------------------------------------------------------------------------ actions
    async def send_clicked(self) -> None:
        extra: dict[str, Any] = {}
        if self.photos:
            extra["photos"] = [photo["id"] for photo in self.photos]
            views = {photo["id"]: photo["view"] for photo in self.photos if photo.get("view")}
            if views:
                extra["photo_views"] = views
        if self.guided and not self.selection:
            extra["locate"] = True
        await self.send(self.draft.strip(), list(self.selection), clear_draft="main", extra=extra)

    async def send(
        self,
        prompt: str,
        selection: list[dict[str, Any]],
        *,
        allow_manual: bool = False,
        clear_draft: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Ask the assistant (blocking call in a worker thread); shows the answer and the preview afterwards."""
        if self.busy or self.storing or self.service.queue.sending is not None:
            ui.notify(t("assistant.agent.busy"), type="warning")
            return
        if not prompt.strip():
            ui.notify(t("assistant.agent.empty_prompt"), type="warning")
            return
        if running_turn(self.service) is not None:
            ui.notify(t("assistant.agent.busy"), type="warning")
            return
        turn = _Turn(seq=next(_TURN_SEQ))
        _TURNS[self.key] = turn
        self.busy = True
        self.awaiting = turn.seq
        self.last_prompt = prompt
        self.last_selection = [dict(item) for item in selection]
        self.last_extra = dict(extra or {})
        if clear_draft == "main":  # the field is free for the next request while the assistant works
            self._set_draft("")
        self.manual_dismissed = False
        self.accept_notes = []
        for panel in live_panels(
            self.key
        ):  # other tabs of the same level show the spinner too
            if panel is not self and not panel.busy:
                panel.busy, panel.awaiting = True, turn.seq
                panel.refresh_all()
        self.refresh_all()
        # an app-level task: it finishes (and its result is delivered) even when this card or its connection is gone
        turn.task = background_tasks.create(
            _run_turn(self.service, turn, prompt, self.last_selection, allow_manual, self.last_extra),
            name="assistant-turn",
        )
        try:
            await asyncio.shield(turn.task)
        except asyncio.CancelledError:
            return  # the page went away; a rebuilt panel picks the result up (poll_turn)
        _deliver_turn(self.key, turn, origin=self, clear_draft=clear_draft)

    def poll_turn(self) -> None:
        """Timer of a panel waiting for a turn: show it once it is done (or stop waiting when it vanished)."""
        if not self.busy or self.awaiting is None:
            return
        turn = _TURNS.get(self.key)
        if turn is None or turn.seq != self.awaiting:
            self.busy, self.awaiting = False, None
            self.refresh_all()
            return
        if turn.done:
            _deliver_turn(self.key, turn)
            return
        label = getattr(self, "_activity_label", None)
        if label is not None and not label.is_deleted:
            label.set_text(activity_line(turn.progress))

    def show_turn(
        self, result: Any, *, primary: bool = True, clear_draft: str | None = None
    ) -> None:
        """Show a finished turn (answer, proposal preview); a directly applied change refreshes the viewers and, on the
        ``primary`` panel, starts the automatic DXF / IFC update."""
        self.busy = False
        self.awaiting = None
        self.result = result
        if result is not None and result.error_kind != "busy" and clear_draft == "main":
            if not result.error:
                self.photos = []
                self.guided = False
                self.mark_mode = False
                if self.canvas is not None and not self.canvas.is_deleted:
                    self.canvas.set_mark_mode(False)
        with self._context():
            if result is not None and getattr(result, "applied", False):
                # full control: applied after the passed QA -- refresh like after an accept and start the automatic exports
                self._after_plan_change()
                key = (
                    "assistant.panel.applied_notify"
                    if self.ifc_export
                    else "assistant.panel.applied_notify_dxf"
                )
                try:
                    ui.notify(
                        t(key, id=str(getattr(result, "edit_id", "") or "")),
                        type="positive",
                    )
                except RuntimeError:  # no page left to notify
                    pass
                if primary:
                    try:
                        self.request_exports()
                    except Exception as error:  # noqa: BLE001 - the change is applied; "Export again" stays possible
                        LOGGER.warning(
                            "assistant panel: automatic update not started (%s)",
                            type(error).__name__,
                        )
            self.sync_views()
            self.refresh_all()

    async def manual_yes(self) -> None:
        await self.send(self.last_prompt, self.last_selection, allow_manual=True, extra=self.last_extra)

    def manual_no(self) -> None:
        self.manual_dismissed = True
        self.render.refresh()

    def clear_chat(self) -> None:
        try:
            self.service.clear_chat()
        except OSError as error:
            ui.notify(str(error), type="negative")
            return
        ui.notify(t("assistant.panel.chat_cleared"))
        self.render.refresh()

    def discard_clicked(self) -> None:
        if self.storing:  # it is being accepted
            return
        self.service.discard()
        self.result = None
        self.sync_preview()
        self.refresh_all()
        ui.notify(t("assistant.panel.discarded"))

    async def accept_clicked(self) -> None:
        pending = self.service.pending()
        if pending is None:
            ui.notify(t("assistant.agent.no_pending"), type="warning")
            self.refresh_all()
            return
        if self.is_locked():
            ui.notify(t("assistant.panel.locked_hint"), type="warning")
            return
        if pending.needs_confirmation:
            self.confirm_dialog(pending)
            return
        await self.accept(confirmed=False)

    def confirm_dialog(self, pending: Any) -> None:
        removed = [
            change_title(entry)
            for entry in pending.summary
            if entry.get("change") == "removed"
        ]
        with (
            ui.dialog() as dialog,
            ui.card()
            .classes("gap-3")
            .style("min-width:380px")
            .mark("assistant-confirm-dialog"),
        ):
            ui.label(t("assistant.panel.confirm_title")).classes("sam-section-title")
            ui.label(
                t("assistant.panel.confirm_body", count=len(pending.summary))
            ).classes("text-sm")
            if removed:
                ui.label(
                    t("assistant.panel.confirm_deletions", items=", ".join(removed))
                ).classes("text-sm").style("color:#ef6b73")

            async def confirm() -> None:
                dialog.close()
                await self.accept(confirmed=True)

            with ui.row().classes("justify-end w-full gap-2"):
                ui.button(
                    t("assistant.panel.confirm_cancel"), on_click=dialog.close
                ).props("flat no-caps").mark("assistant-confirm-cancel")
                ui.button(
                    t("assistant.panel.confirm_ok"), icon="check", on_click=confirm
                ).props("unelevated no-caps color=positive").mark(
                    "assistant-confirm-ok"
                )
        dialog.open()

    async def accept(self, *, confirmed: bool) -> None:
        if self.storing:  # a second click before the first one is stored
            return
        edit_id, error = await self._store(self.service.accept, confirmed=confirmed)
        with self._context():
            self._accepted(edit_id, error)

    def _accepted(self, edit_id: Any, error: Exception | None) -> None:
        if error is not None:
            message = _change_error(error)
            if getattr(error, "key", "") in (
                "assistant.history.outdated",
                "assistant.history.ambiguous",
            ):
                self.service.discard()
                self.result = None
                message = f"{message} {t('assistant.panel.ask_again')}"
                self.sync_preview()
            self.accept_notes = [message]
            self.queue._notify(message)
            self.refresh_all()
            return
        report = getattr(self.service, "last_accept_report", None)
        notes = [str(note) for note in (getattr(report, "notes", None) or [])]
        rebased = dict(getattr(report, "rebased", None) or {})
        if rebased:
            notes.insert(
                0,
                t(
                    "assistant.panel.rebased",
                    mapping=", ".join(f"{old} → {new}" for old, new in rebased.items()),
                ),
            )
        self.accept_notes = notes
        self.result = None
        self._after_plan_change()
        self.queue._notify(
            t(
                "assistant.panel.accepted"
                if self.ifc_export
                else "assistant.panel.accepted_dxf",
                id=edit_id,
            ),
            "positive",
        )
        self.request_exports()
        self.refresh_all()

    async def undo_clicked(self, edit: dict[str, Any]) -> None:
        if self.is_locked():
            ui.notify(t("assistant.panel.locked_hint"), type="warning")
            return
        summary = list(edit.get("summary") or [])
        if len(summary) > UNDO_CONFIRM_COUNT or any(
            entry.get("change") == "removed" for entry in summary
        ):
            edit_id = str(edit.get("id") or "")
            with (
                ui.dialog() as dialog,
                ui.card()
                .classes("gap-3")
                .style("min-width:360px")
                .mark("assistant-undo-dialog"),
            ):
                ui.label(t("assistant.panel.undo_confirm_title", id=edit_id)).classes(
                    "sam-section-title"
                )
                ui.label(
                    t("assistant.panel.undo_confirm_body", count=len(summary))
                ).classes("text-sm")

                async def confirm() -> None:
                    dialog.close()
                    await self.undo(edit_id)

                with ui.row().classes("justify-end w-full gap-2"):
                    ui.button(
                        t("assistant.panel.confirm_cancel"), on_click=dialog.close
                    ).props("flat no-caps").mark("assistant-undo-cancel")
                    ui.button(
                        t("assistant.panel.undo"), icon="undo", on_click=confirm
                    ).props("unelevated no-caps color=warning").mark(
                        "assistant-undo-ok"
                    )
            dialog.open()
            return
        await self.undo(str(edit.get("id") or ""))

    async def undo(self, edit_id: str) -> None:
        if self.storing:  # a second click before the first one is stored
            return
        _report, error = await self._store(self.service.undo, edit_id)
        with self._context():
            if error is not None:
                self.queue._notify(_change_error(error))
            else:
                self.result = None
                self.accept_notes = []
                self._after_plan_change()
                self.queue._notify(t("assistant.panel.undone", id=edit_id), "positive")
                self.request_exports()
            self.refresh_all()

    def retry_exports(self) -> None:
        """'Export again' after a failed automatic update: run the DXF / IFC update queue once more (the edit is kept)."""
        if self.is_locked():
            ui.notify(t("assistant.panel.locked_hint"), type="warning")
            return
        self.request_exports()
        self.refresh_all()

    def _refresh_selection(self) -> None:
        """Bring the selection in line with the plan on disk (new labels, vanished elements dropped)."""
        try:
            collected = self.queue.marking_ids()
            self.selection = [item for item in self.service.refresh_selections(self.selection)
                              if str(item.get("id")) not in collected]
        except Exception as error:  # noqa: BLE001
            LOGGER.warning(
                "assistant panel: selection refresh failed (%s)", type(error).__name__
            )
            self.selection = []

    def _after_plan_change(self) -> None:
        """The plan on disk changed: refresh the selection and the shown view."""
        self._refresh_selection()
        self._keep()
        self.sync_views()
        self.chips.refresh()


def assistant_available(project: Any, level_id: str, mode: str | None = None) -> bool:
    """True when the assistant is enabled, configured and the level's project type can be edited (indoor: its ortho
    plan_model); reads only the assistant settings while it is switched off."""
    try:
        from samcloud.assistant.settings import load_settings

        if not load_settings().enabled:
            return False
        from samcloud.assistant.service import AssistantService

        return bool(AssistantService(project, level_id, mode=mode).is_available()[0])
    except Exception as error:  # noqa: BLE001 - a broken assistant never breaks the page
        LOGGER.warning("assistant panel: not available (%s)", type(error).__name__)
        return False


def assistant_unavailable_reason(
    project: Any, level_id: str, mode: str | None = None
) -> str | None:
    """i18n key of the one hint line the page shows instead of the panel: the assistant is enabled and configured, but
    the project type / level cannot be edited (no plan yet, outdoor without environment chain, outdoor pending).  None
    while the assistant is off, not configured (the settings page tells that) or available.  Reads only the assistant
    settings while it is switched off."""
    try:
        from samcloud.assistant.settings import load_settings

        if not load_settings().enabled:
            return None
        from samcloud.assistant.domains.registry import DOMAIN_REASONS
        from samcloud.assistant.service import AssistantService

        available, reason = AssistantService(
            project, level_id, mode=mode
        ).is_available()
    except Exception as error:  # noqa: BLE001 - a broken assistant never breaks the page
        LOGGER.warning(
            "assistant panel: availability unknown (%s)", type(error).__name__
        )
        return None
    if available or reason not in DOMAIN_REASONS:
        return None
    return reason


def create_panel(
    project: Any, level_id: str, *, mode: str | None = None, **callbacks: Any
) -> AssistantPanel | None:
    """The panel for a project level, or None when the assistant is off, not configured or the level cannot be edited.

    ``mode`` is the project mode of the page (picks the project's assistant domain).  Reads only the assistant settings
    when the assistant is switched off (no credentials, no plan)."""
    try:
        from samcloud.assistant.settings import load_settings

        if not load_settings().enabled:
            return None
        from samcloud.assistant.service import AssistantService

        service = AssistantService(project, level_id, mode=mode)
        available, _reason = service.is_available()
    except Exception as error:  # noqa: BLE001 - a broken assistant never breaks the page
        LOGGER.warning("assistant panel: not available (%s)", type(error).__name__)
        return None
    if not available:
        return None
    return AssistantPanel(service, **callbacks)


__all__ = [
    "AssistantPanel",
    "live_panels",
    "running_turn",
    "assistant_available",
    "assistant_unavailable_reason",
    "claims_change",
    "create_panel",
    "change_details",
    "change_title",
    "model_box",
    "model_to_plan",
    "plan_to_model",
    "element_ref",
    "rings_of",
    "shift_ring",
    "usage_text",
]
