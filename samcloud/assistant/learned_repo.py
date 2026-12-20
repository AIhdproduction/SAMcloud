# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The repository part of the learned-tools library: proven entries in ``samcloud/learned/``.

Layout (clear split by scope and category)::

    samcloud/learned/indoor/{objects,checks,ops}/<entry id>/
    samcloud/learned/outdoor/{objects,checks,ops}/<entry id>/
        script.py   (scripts: the read-only code, run only in the sandbox)  |  entry.json (object types / checks)
        meta.json   {id, kind, category, name, trigger, scope, stats (per project), origin (provider / model that made
                     it), created, updated, state, hash, reason}

Rules:

* **Admission without a human review**: an entry is written here only by the promotion code of
  :class:`samcloud.assistant.learned_tools.Library` and only when the MEASUREMENT says it is better
  (:func:`measured_better`): state trusted / auto, proven runs (the same QA gate, hard vetoes, photo / depth evidence
  and score guard of the review / auto stage), at least one run with a score gain, no run with a hard veto, an error or
  a worse value.  The model's own claim never counts.  Everything else stays in the local candidate store outside the
  repository.
* **Loading**: the pipeline reads ``samcloud/learned/<kind>/**`` (only the scope of the run) plus the local store
  (:func:`load_entries`); a local entry with the same hash wins.
* **Retire**: an entry that throws or makes a value worse in a project is retired (:func:`set_state`); the state is in
  its ``meta.json`` and a retired entry is never applied automatically.
* Scripts never write here: they run in the sandbox (no file, network or process rights) and only return edit
  proposals; this module is the only writer.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

CATEGORIES = ("objects", "checks", "ops")
KINDS = ("indoor", "outdoor")
META = "meta.json"
SCRIPT = "script.py"
ENTRY = "entry.json"
REPO_STATES = ("trusted", "auto")


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def repo_root(settings: Any = None) -> Path:
    """``samcloud/learned`` (setting ``review_learned_repo_dir`` overrides it, e.g. a temp folder in tests)."""
    configured = str(getattr(settings, "review_learned_repo_dir", "") or "").strip()
    if configured:
        return Path(configured)
    from samcloud.assistant.knowledge.paths import _under_pytest

    if _under_pytest():  # a test never writes into the shipped folder
        import os
        import tempfile

        return Path(tempfile.gettempdir()) / f"samcloud_learned_pytest_{os.getpid()}"
    return Path(__file__).resolve().parents[1] / "learned"


def category_of(definition: dict[str, Any]) -> str:
    """``ops`` for an edit script, ``objects`` for an object type, ``checks`` for a check script."""
    if str(definition.get("category_kind") or "") in CATEGORIES:
        return str(definition["category_kind"])
    kind = str(definition.get("kind") or "")
    if kind == "object_type":
        return "objects"
    if kind == "check":
        return "checks"
    return "ops"


def measured_better(manifest: dict[str, Any]) -> tuple[bool, str]:
    """Whether the measurement says the entry is better (see the module doc); (verdict, why)."""
    state = str(manifest.get("status") or "")
    if state not in REPO_STATES:
        return False, f"state {state or 'candidate'} (needs trusted / auto)"
    runs = [item for item in manifest.get("runs") or [] if isinstance(item, dict)]
    if not runs:
        return False, "no measured run"
    if any(item.get("hard_veto") for item in runs):
        return False, "a run violated a hard veto"
    if any(item.get("failed") or item.get("crashed") for item in runs):
        return False, "a run failed"
    if any(item.get("taken_back") for item in runs):
        return False, "a run was taken back (a value got worse)"
    deltas = []
    for item in runs:
        try:
            if item.get("score_delta") is not None:
                deltas.append(float(item["score_delta"]))
        except (TypeError, ValueError):
            continue
    if any(delta < 0.0 for delta in deltas):
        return False, "a run lowered the score"
    if not any(delta > 0.0 for delta in deltas):
        return False, "no measured score gain"
    if not any(item.get("proven") and int(item.get("accepted") or 0) > 0 for item in runs):
        return False, "no accepted edit"
    return True, f"measured better in {sum(1 for d in deltas if d > 0)} runs, nothing worse"


def _folder(root: Path, kind: str, category: str, entry_id: str) -> Path:
    return Path(root) / ("outdoor" if kind == "outdoor" else "indoor") / category / str(entry_id)


def _meta(entry_id: str, definition: dict[str, Any], manifest: dict[str, Any], category: str,
          previous: dict[str, Any] | None, why: str) -> dict[str, Any]:
    from samcloud.assistant.learned_tools import success_stats

    origin = dict(manifest.get("origin") or {})
    return {"id": entry_id, "kind": str(definition.get("domain") or "indoor"), "category": category,
            "name": definition.get("name"), "purpose": definition.get("purpose"),
            "trigger": manifest.get("trigger") or {}, "scope": str(definition.get("domain") or "indoor"),
            "stats": success_stats(manifest), "origin": {"provider": origin.get("provider"), "model": origin.get("model"),
                                                          "project": origin.get("project")},
            "created": (previous or {}).get("created") or origin.get("date") or _now(), "updated": _now(),
            "state": str(manifest.get("status") or "trusted"), "hash": manifest.get("hash"), "reason": why}


def publish(entry_id: str, definition: dict[str, Any], manifest: dict[str, Any], *, root: Path) -> Path | None:
    """Write (or update) one measured-better entry in the repository folder; the promotion code is the only caller.
    Returns the folder, None when the measurement does not say better (nothing is written)."""
    better, why = measured_better(manifest)
    if not better:
        return None
    kind = "outdoor" if definition.get("domain") == "outdoor" else "indoor"
    category = category_of(definition)
    folder = _folder(root, kind, category, entry_id)
    previous = _read(folder / META)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if definition.get("code"):
            (folder / SCRIPT).write_text(str(definition["code"]), encoding="utf-8")
        definition_out = {key: value for key, value in definition.items() if key != "code"}
        (folder / ENTRY).write_text(json.dumps(definition_out, indent=2, ensure_ascii=False, sort_keys=True),
                                    encoding="utf-8")
        (folder / META).write_text(json.dumps(_meta(entry_id, definition, manifest, category, previous, why), indent=2,
                                              ensure_ascii=False, sort_keys=True), encoding="utf-8")
    except OSError as error:
        LOGGER.warning("learned repo: %s not written (%s)", entry_id, error)
        return None
    return folder


def set_state(entry_id: str, kind: str, state: str, reason: str, *, root: Path) -> bool:
    """Change the state of a repository entry (e.g. ``retired`` after an error / a worse value); True when found."""
    for category in CATEGORIES:
        folder = _folder(root, kind, category, entry_id)
        meta = _read(folder / META)
        if meta is None:
            continue
        meta.update(state=str(state), updated=_now(), reason=str(reason)[:300])
        if state == "retired":
            meta["retired_at"] = _now()
        try:
            (folder / META).write_text(json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        except OSError as error:
            LOGGER.warning("learned repo: state of %s not written (%s)", entry_id, error)
            return False
        return True
    return False


def _read(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def repo_entries(kind: str, *, root: Path) -> list[Any]:
    """The repository entries of ONE scope (``samcloud/learned/<kind>/**``) as library entries (definition with the
    code, manifest = meta with ``status`` = state); broken or hash-changed entries are skipped."""
    from samcloud.assistant.learned_tools import LibraryEntry, script_hash

    kind = "outdoor" if str(kind) == "outdoor" else "indoor"
    found: list[Any] = []
    base = Path(root) / kind
    if not base.is_dir():
        return found
    for category in CATEGORIES:
        folder = base / category
        if not folder.is_dir():
            continue
        for entry_dir in sorted(folder.iterdir()):
            meta = _read(entry_dir / META)
            definition = _read(entry_dir / ENTRY)
            if meta is None or definition is None or definition.get("domain", kind) != kind:
                continue
            if (entry_dir / SCRIPT).is_file():
                definition["code"] = (entry_dir / SCRIPT).read_text(encoding="utf-8")
                if meta.get("hash") and script_hash(definition) != meta.get("hash"):
                    LOGGER.warning("learned repo: %s skipped (script changed outside SAMcloud)", entry_dir.name)
                    continue
            manifest = {**meta, "status": meta.get("state"), "source": "repo"}
            found.append(LibraryEntry(entry_dir.name, definition, manifest))
    return found


def load_entries(kind: str, library: Any, *, root: Path) -> list[Any]:
    """The scripts of a run: the local store (``library.script_entries(kind)``) plus the repository entries of the
    scope that the local store does not have (same hash = the local one wins)."""
    local = list(library.script_entries(kind)) if library is not None else []
    hashes = {entry.manifest.get("hash") for entry in local}
    return local + [entry for entry in repo_entries(kind, root=root) if entry.manifest.get("hash") not in hashes]


__all__ = ["CATEGORIES", "load_entries", "measured_better", "publish", "repo_entries", "repo_root", "set_state"]
