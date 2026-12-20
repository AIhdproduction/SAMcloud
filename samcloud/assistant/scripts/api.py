# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tool interface of the agent scripts: ``run_script`` plus one tool per adopted script.

The review (``samcloud/assistant/review.py``) adds :func:`script_tool_specs` to the model's tools, routes a call of
one of them to :func:`handle_script_call` and passes the returned ``edits`` through its normal QA gate (they are never
applied here).  After the review it reports the scores with :func:`record_run_outcome`; the usage counters it needs
are collected in :attr:`ScriptContext.usage` (the caller adds the QA outcome with :func:`note_qa_outcome`).
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from samcloud.assistant.scripts import store
from samcloud.assistant.scripts.checker import ALLOWED_MODULES, check_code
from samcloud.assistant.scripts.config import ScriptSettings, load_script_settings
from samcloud.assistant.scripts.sandbox import SandboxLimits, run_sandboxed

LOGGER = logging.getLogger(__name__)

RUN_SCRIPT = "run_script"
ADOPTED_PREFIX = "script_"
TOOL_PREFIXES = ("mcp__samcloud__",)
MAX_REASON_CHARS = 300


@dataclass
class ScriptContext:
    """What a script may see: the caller's JSON snapshot of the plan / scene (``data``) and nothing else.

    ``usage`` is filled by :func:`handle_script_call` (``{script_id: {"calls", "ok_calls", "errors", "timeouts",
    "proposed", "results", "accepted", "rejected", "last_error"}}``) and is what :func:`record_run_outcome` expects.
    """

    kind: str
    scope: str
    project_hash: str
    data: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    new_candidates: int = 0


# ------------------------------------------------------------------------------------------------------------ ops
def allowed_ops(kind: str) -> dict[str, dict[str, Any]]:
    """``{op name: JSON schema}`` of the edit ops the normal edit tools of ``kind`` use (full tier); {} when unknown."""
    try:
        if kind == "outdoor":
            from samcloud.assistant.domains.outdoor_edits import OPS as OUTDOOR_OPS

            return {name: copy.deepcopy(getattr(spec, "schema", {}) or {}) for name, spec in OUTDOOR_OPS.items()}
        from samcloud.assistant.edits import OPS
        from samcloud.assistant.edits_full import FULL_OPS

        merged = {**OPS, **FULL_OPS}
        return {name: copy.deepcopy(getattr(spec, "schema", {}) or {}) for name, spec in merged.items()}
    except Exception as error:  # noqa: BLE001 - op lists are only used for validation and the description
        LOGGER.debug("script ops for %s unavailable: %s", kind, error)
        return {}


def _normalize_edit(raw: Any, ops: dict[str, dict[str, Any]], default_reason: str) -> tuple[dict[str, Any] | None, str]:
    """``({"op", "target", "params", "reason"}, "")`` or ``(None, why it was dropped)``; accepts the flat form
    ``{"op": ..., "target": ..., <params>}`` as well."""
    if not isinstance(raw, dict):
        return None, "an edit must be an object {op, target, params}"
    op = str(raw.get("op") or "").strip()
    if not op:
        return None, "an edit has no 'op'"
    if ops and op not in ops:
        return None, f"unknown op '{op}'"
    if "params" in raw and isinstance(raw.get("params"), dict):
        params = dict(raw["params"])
    else:
        params = {key: value for key, value in raw.items() if key not in ("op", "target", "reason", "params")}
    reason = str(raw.get("reason") or params.pop("reason", "") or default_reason)[:MAX_REASON_CHARS]
    target = raw.get("target", params.pop("target", None))
    if any(str(key).startswith("_") for key in params):
        return None, f"{op}: parameters starting with '_' are internal"
    schema = ops.get(op) or {}
    properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else None
    if properties is not None:
        unknown = sorted(str(key) for key in params if key not in properties)
        if unknown and schema.get("additionalProperties") is False:
            allowed = ", ".join(sorted(key for key in properties if key != "target"))
            return None, f"{op}: unknown parameter(s) {', '.join(unknown)}; allowed: {allowed}"
        missing = [key for key in schema.get("required") or [] if key != "target" and key not in params]
        if missing:
            return None, f"{op}: missing parameter(s) {', '.join(missing)}"
        if "target" in (schema.get("required") or []) and not target:
            return None, f"{op}: needs a target id"
    try:
        json.dumps(params, allow_nan=False)
    except (TypeError, ValueError):
        return None, f"{op}: parameters are not plain JSON"
    return {"op": op, "target": None if target in (None, "") else str(target), "params": params,
            "reason": reason}, ""


def validate_edits(raw_edits: list[Any], kind: str, *, max_edits: int, default_reason: str) -> tuple[list[dict], list[str]]:
    ops = allowed_ops(kind)
    edits: list[dict[str, Any]] = []
    warnings: list[str] = []
    for index, raw in enumerate(raw_edits or []):
        if len(edits) >= max_edits:
            warnings.append(f"only the first {max_edits} edits are kept")
            break
        edit, why = _normalize_edit(raw, ops, default_reason)
        if edit is None:
            warnings.append(f"edit {index}: {why}")
        else:
            edits.append(edit)
    return edits, warnings[:20]


# ---------------------------------------------------------------------------------------------------------- specs
def _run_script_description(kind: str, settings: ScriptSettings, compact: bool) -> str:
    ops = sorted(allowed_ops(kind))
    modules = ", ".join(sorted(ALLOWED_MODULES))
    text = (
        "Write and run your own small Python analysis script on the plan snapshot when no existing tool measures "
        "what you need (e.g. collinear wall groups, gaps between rooms, objects that overlap, roads that stop at a "
        "vehicle). The code must define def run(data, params) -> dict returning {'result': <JSON>, 'edits': [<op "
        "dicts>]}. data['elements'] is a list of rows with id and type. Use row.get('outline', []) for [x,y] "
        "vertices and row.get('points', []) for sparse [x,y,z] samples. Both are optional. Read data['frame'] "
        "for units and coordinates. Indoor only: 'plan' = walls / openings / furniture / rooms in plan metres, 'photos' = cameras "
        "with P (3x4, plan metres -> mask pixels) and SAM mask contours per view and class, 'cloud_quality' = the thin "
        "elements); params = your parameters. "
        f"Imports allowed: {modules}. No files, network, os/sys, open/exec/eval, no names or attributes starting "
        f"with '_' (even loop variables), no id/type/dir builtins or classes. Use item_id and isinstance. "
        f"Limit {settings.scripts_max_code_chars} source characters, {settings.scripts_timeout_s:g} s, output limit "
        f"{settings.scripts_max_output_kb} KB. "
        "An edit is {'op': <name>, 'target': <element id>, 'params': {...}, 'reason': <evidence>} with the same "
        "ops and parameters as the edit tools; edits are NOT applied directly: they pass the same QA gate as your "
        "other edits. Write generic code (no hard-coded ids or coordinates; take thresholds from params) and give "
        "a short generic purpose: a script that improves the score on several projects is adopted automatically "
        "and becomes a tool for every later review."
    )
    if not compact and ops:
        text += f" Ops for this review: {', '.join(ops)}."
    if not compact:
        text += (" Example: import numpy as np\\ndef run(data, params):\\n    walls = [e for e in data.get('elements', "
                 "[]) if e.get('type') == 'wall']\\n    return {'result': {'walls': len(walls)}, 'edits': []}")
    return text


def _run_script_spec(kind: str, settings: ScriptSettings, compact: bool) -> dict[str, Any]:
    return {
        "name": RUN_SCRIPT,
        "description": _run_script_description(kind, settings, compact),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "snake_case name, e.g. wall_gap_finder (max 40 chars)."},
                "purpose": {"type": "string", "description": "One generic sentence: what the script measures / fixes."},
                "code": {"type": "string", "description": "Python source defining run(data, params)."},
                "params": {"type": "object", "description": "Parameter values for this run (thresholds etc.)."},
                "params_schema": {"type": "object",
                                  "description": "Optional JSON schema of params, used when the script becomes a tool."},
            },
            "required": ["name", "purpose", "code"],
            "additionalProperties": False,
        },
    }


def adopted_tool_name(meta: dict[str, Any]) -> str:
    return ADOPTED_PREFIX + store.sanitize_name(meta.get("name"))


def script_tool_specs(kind: str, *, compact: bool = False) -> list[dict[str, Any]]:
    """Tool schemas ``{"name", "description", "parameters"}``: ``run_script`` plus one ``script_<name>`` per adopted
    script of ``kind``; [] when scripts are switched off.  ``compact`` shortens the descriptions (small context).
    Never raises."""
    try:
        settings = load_script_settings()
        if not settings.scripts_enabled:
            return []
        specs = [_run_script_spec(kind, settings, compact)]
        for meta in store.adopted_scripts(kind):
            purpose = str(meta.get("purpose") or "")
            description = (f"Adopted SAMcloud script (sandboxed, runs on the review snapshot): {purpose} "
                           "Returns {result, edits}; its edits pass the QA gate like your own.")
            specs.append({"name": adopted_tool_name(meta), "description": description[:600 if compact else 1200],
                          "parameters": store.sanitize_schema(meta.get("params_schema"))})
        return specs
    except Exception as error:  # noqa: BLE001
        LOGGER.warning("script tools unavailable: %s", error)
        return []


# ----------------------------------------------------------------------------------------------------------- calls
def _strip_prefix(name: str) -> str:
    for prefix in TOOL_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _usage(ctx: ScriptContext, script_id: str) -> dict[str, Any]:
    entry = ctx.usage.setdefault(script_id, {})
    for key in ("calls", "ok_calls", "errors", "timeouts", "proposed", "results", "accepted", "rejected"):
        entry.setdefault(key, 0)
    return entry


def note_qa_outcome(ctx: ScriptContext, script_id: str, accepted: int, rejected: int, *, used: bool | None = None) -> None:
    """Add the QA outcome of a script's edits (and optionally whether the agent used its measurement)."""
    if not script_id:
        return
    entry = _usage(ctx, script_id)
    entry["accepted"] += max(0, int(accepted or 0))
    entry["rejected"] += max(0, int(rejected or 0))
    if used is not None:
        entry["used"] = bool(used)


def _fail(error: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "result": None, "edits": [], "error": error, **extra}


def _execute(ctx: ScriptContext, meta: dict[str, Any] | None, code: str, params: dict[str, Any],
             settings: ScriptSettings, name: str, purpose: str) -> dict[str, Any]:
    limits = SandboxLimits(timeout_s=settings.scripts_timeout_s, memory_mb=settings.scripts_memory_mb,
                           max_output_bytes=settings.scripts_max_output_kb * 1024,
                           max_input_bytes=settings.scripts_max_input_mb * 1024 * 1024)
    outcome = run_sandboxed(code, ctx.data if isinstance(ctx.data, dict) else {}, params, limits=limits)
    script_id = str(meta["id"]) if meta else ""
    entry = _usage(ctx, script_id) if script_id else None
    extra = {"script_id": script_id or None, "status": (meta or {}).get("status", "not stored"),
             "seconds": outcome.seconds}
    if entry is not None:
        entry["calls"] += 1
    if not outcome.ok:
        if entry is not None:
            if outcome.error_kind == "timeout":
                entry["timeouts"] += 1
            elif outcome.error_kind != "input_too_large":  # the caller's snapshot, not the script's fault
                entry["errors"] += 1
            entry["last_error"] = outcome.error[:300]
        return _fail(outcome.error, error_kind=outcome.error_kind, log=outcome.log, **extra)
    default_reason = f"script {name}: {purpose}"[:MAX_REASON_CHARS]
    edits, warnings = validate_edits(outcome.edits, ctx.kind, max_edits=settings.scripts_max_edits,
                                     default_reason=default_reason)
    if entry is not None:
        entry["ok_calls"] += 1
        entry["proposed"] += len(edits)
        if outcome.result not in (None, {}, [], "") or edits:
            entry["results"] += 1
    result = {"ok": True, "result": outcome.result, "edits": edits, "error": "", "log": outcome.log,
              "warnings": warnings, **extra}
    if edits:
        result["note"] = "These edits are not applied yet: they go through the QA gate now."
    return result


def handle_script_call(name: str, args: dict, ctx: ScriptContext) -> dict:
    """Run ``run_script`` or an adopted ``script_<name>`` tool; returns ``{"ok", "result", "edits", "error", ...}``.

    ``edits`` are validated op dicts ``{"op", "target", "params", "reason"}``, NOT applied: the caller passes them
    through its QA gate.  Never raises."""
    try:
        settings = load_script_settings()
        if not settings.scripts_enabled:
            return _fail("agent scripts are switched off (scripts_enabled: false)")
        tool = _strip_prefix(str(name or ""))
        args = dict(args or {})
        if tool == RUN_SCRIPT:
            return _run_new_script(args, ctx, settings)
        if tool.startswith(ADOPTED_PREFIX):
            return _run_adopted(tool, args, ctx, settings)
        return _fail(f"unknown script tool '{tool}'")
    except Exception as error:  # noqa: BLE001 - a script tool never breaks the review
        LOGGER.warning("script tool %s failed: %s", name, error)
        return _fail(f"script tool error: {type(error).__name__}: {error}")


def _run_new_script(args: dict[str, Any], ctx: ScriptContext, settings: ScriptSettings) -> dict[str, Any]:
    code = args.get("code")
    name = store.sanitize_name(args.get("name"))
    purpose = store.sanitize_purpose(args.get("purpose"))
    if not purpose:
        return _fail("give a short generic 'purpose' for the script")
    from samcloud.assistant.tools import object_argument

    try:
        params = object_argument(args.get("params", {}), "params")
    except ValueError as error:
        return _fail(str(error), error_kind="arguments", hint="Pass params as an object, for example {\"radius_m\": 2}.")
    if isinstance(code, str):
        lines = code.strip().splitlines()
        if len(lines) >= 3 and lines[0].lower() in ("```python", "```py", "```") and lines[-1] == "```":
            code = "\n".join(lines[1:-1])
    check = check_code(code if isinstance(code, str) else "", max_chars=settings.scripts_max_code_chars)
    if not check.ok:
        return _fail(check.message(), error_kind="static",
                     hint="Define run(data, params). Use item_id instead of id and named loop variables instead of _. "
                          "Use only listed imports and return a small JSON result.")
    allow_new = ctx.new_candidates < settings.scripts_max_new_per_run
    meta, state = store.register_candidate(ctx.kind, name, purpose, code, args.get("params_schema"),
                                           allow_new=allow_new)
    if meta is not None and state != "existing":
        ctx.new_candidates += 1
    if meta is not None and meta.get("status") == store.STATUS_RETIRED:
        errors = "; ".join(meta.get("last_errors") or [])[:300]
        return _fail(f"this exact script was retired after repeated failures ({meta.get('retired_reason')}"
                     + (f"; last errors: {errors}" if errors else "") + "). Change the code.",
                     script_id=meta.get("id"), status=store.STATUS_RETIRED)
    return _execute(ctx, meta, check.normalized, params, settings, name, purpose)


def _run_adopted(tool: str, args: dict[str, Any], ctx: ScriptContext, settings: ScriptSettings) -> dict[str, Any]:
    target = None
    for meta in store.adopted_scripts(ctx.kind):
        if adopted_tool_name(meta) == tool:
            target = meta
            break
    if target is None:
        return _fail(f"no adopted script '{tool}' for {ctx.kind}")
    code = store.load_code(str(target["id"]))
    if not code:
        return _fail(f"the code of '{tool}' is missing")
    check = check_code(code, max_chars=max(settings.scripts_max_code_chars, len(code)))
    if not check.ok:  # adoption never lifts the sandbox: the code is checked again on every run
        return _fail(check.message(), error_kind="static", script_id=target["id"])
    params = args.get("params") if set(args) == {"params"} and isinstance(args.get("params"), dict) else args
    return _execute(ctx, target, check.normalized, params, settings, str(target.get("name") or tool),
                    str(target.get("purpose") or ""))


# -------------------------------------------------------------------------------------------- outcome and export
def record_run_outcome(project_hash: str, kind: str, used_scripts: dict[str, dict], score_before: float,
                       score_after: float) -> list[str]:
    """Update the candidates' stats with one review's outcome; returns the ids adopted in this call.  ``used_scripts``
    is :attr:`ScriptContext.usage` (``{script_id: counters}``).  Never raises."""
    try:
        return store.record_outcome(project_hash, kind, used_scripts or {}, score_before, score_after)
    except Exception as error:  # noqa: BLE001
        LOGGER.warning("script outcomes not recorded: %s", error)
        return []


def export_adopted_to_repo(library_dir: Path | None = None) -> list[Path]:
    """Write the adopted scripts (scrubbed, counts only) to ``samcloud/assistant/scripts_library/<kind>/<name>/``;
    returns the written files.  Never raises."""
    try:
        return store.export_adopted(library_dir)
    except Exception as error:  # noqa: BLE001
        LOGGER.warning("script export failed: %s", error)
        return []
