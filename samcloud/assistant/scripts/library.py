# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The local expert-script library of the tournament: versions per task slot, the ledger and the retire rule.

Layout (``scripts_dir()`` = ``<knowledge_dir>/scripts``, env override ``SAMCLOUD_AI_KNOWLEDGE_DIR``)::

    <scripts>/<slot>/vN.py           the normalised source of version N (contract: run(evidence))
    <scripts>/<slot>/vN.json         id, parent (lineage), created, rationale, hash, behaviour, status, gate ...
    <scripts>/<slot>/ledger.jsonl    one line per version per tournament run (runs, wins, deltas, project hash, time)
    <scripts>/<slot>/retired/vN.*    retired versions (moved here, never deleted, for review)
    <scripts>/<slot>/evidence/<project hash>.json   the last evidence package of a project (hold-out fast path)
    <scripts>/<slot>/references/<id>.py              migrated old candidates (read-only references for the AI)

``v0`` is the built-in pipeline (no file, never retired).  Status of a stored version: ``active`` (runs in every
tournament), ``pending`` (waits for the hold-out gate or a free active place), ``rejected`` (failed the hold-out gate;
kept for the record), ``retired`` (moved to ``retired/``).  Nothing here deletes a file.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

from samcloud.assistant.scripts import store
from samcloud.assistant.scripts.checker import ALLOWED_MODULES, normalize_code
from samcloud.assistant.scripts.config import ScriptSettings, load_script_settings
from samcloud.assistant.scripts.slots import SLOTS, V0

LOGGER = logging.getLogger(__name__)

ACTIVE = "active"
PENDING = "pending"
REJECTED = "rejected"
RETIRED = "retired"
LEDGER = "ledger.jsonl"
_VERSION = re.compile(r"^v([1-9][0-9]{0,5})$")
EPS = 1e-9


# ------------------------------------------------------------------------------------------------------------ paths
def slot_dir(slot_name: str) -> Path:
    if slot_name not in SLOTS:
        raise ValueError(f"unknown slot {slot_name!r}")
    return store.scripts_dir() / slot_name


def retired_dir(slot_name: str) -> Path:
    return slot_dir(slot_name) / "retired"


def ledger_path(slot_name: str) -> Path:
    return slot_dir(slot_name) / LEDGER


def evidence_path(slot_name: str, project_hash: str) -> Path:
    if not re.fullmatch(r"[0-9a-z_]{1,64}", str(project_hash or "")):
        raise ValueError("bad project hash")
    return slot_dir(slot_name) / "evidence" / f"{project_hash}.json"


def version_number(version_id: str) -> int:
    match = _VERSION.fullmatch(str(version_id or ""))
    return int(match.group(1)) if match else 0


# ------------------------------------------------------------------------------------------------------- hashing
class _Canonical(ast.NodeTransformer):
    """Renames every local name / argument / function (not ``run``, builtins, modules or attributes) to ``n0, n1 ...`` in
    order of appearance and drops docstrings, so renamed or re-commented copies hash the same."""

    KEEP = frozenset(dir(builtins)) | {name.split(".")[0] for name in ALLOWED_MODULES} | {"run", "np"}

    def __init__(self) -> None:
        self.names: dict[str, str] = {}

    def _name(self, name: str) -> str:
        if name in self.KEEP:
            return name
        return self.names.setdefault(name, f"n{len(self.names)}")

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._name(node.id)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._name(node.arg)
        node.annotation = None
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._name(node.name)
        node.returns = None
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant) \
                and isinstance(node.body[0].value.value, str) and len(node.body) > 1:
            node.body = node.body[1:]
        self.generic_visit(node)
        return node

    def visit_Module(self, node: ast.Module) -> ast.AST:
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant) \
                and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:]
        self.generic_visit(node)
        return node


def ast_hash(code: str) -> str:
    """sha256 of the canonical AST (comments, formatting, docstrings and local names do not matter)."""
    try:
        tree = _Canonical().visit(ast.parse(code))
        text = ast.dump(tree, annotate_fields=False, include_attributes=False)
    except (SyntaxError, ValueError, RecursionError):
        text = normalize_code(code)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(value: Any, digits: int = 4) -> Any:
    if isinstance(value, float):
        return None if not math.isfinite(value) else round(value, digits)
    if isinstance(value, dict):
        return {str(key): _canonical_json(item, digits) for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))
                if str(key) != "reason"}  # the free text of an op does not change what it does
    if isinstance(value, (list, tuple)):
        return [_canonical_json(item, digits) for item in value]
    return value


def behaviour_hash(output: Any) -> str:
    """sha256 of a version's output on one evidence package (rounded numbers, op reasons ignored)."""
    text = json.dumps(_canonical_json(output), sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------------------------- io
def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, data: dict[str, Any]) -> None:
    store._write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _meta_paths(slot_name: str, include_retired: bool) -> list[Path]:
    folders = [slot_dir(slot_name)] + ([retired_dir(slot_name)] if include_retired else [])
    paths = []
    for folder in folders:
        if folder.is_dir():
            paths.extend(path for path in folder.glob("v*.json") if _VERSION.fullmatch(path.stem))
    return paths


def all_versions(slot_name: str, *, include_retired: bool = True) -> list[dict[str, Any]]:
    """Every stored version meta of a slot (retired ones too unless ``include_retired`` is False), by number."""
    metas = []
    for path in _meta_paths(slot_name, include_retired):
        meta = _read_json(path)
        if meta and meta.get("id") == path.stem:
            metas.append(meta)
    metas.sort(key=lambda meta: version_number(str(meta.get("id"))))
    return metas


def load_version(slot_name: str, version_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """``(meta, code)`` of a stored version (also a retired one); ``v0`` gives the built-in no-op."""
    from samcloud.assistant.scripts.slots import V0_CODE

    if version_id == V0:
        return {"id": V0, "slot": slot_name, "status": ACTIVE, "parent": None, "source": "builtin"}, V0_CODE
    if not version_number(version_id):
        return None, None
    for folder in (slot_dir(slot_name), retired_dir(slot_name)):
        meta = _read_json(folder / f"{version_id}.json")
        if meta is not None:
            try:
                code = (folder / f"{version_id}.py").read_text(encoding="utf-8")
            except OSError:
                return meta, None
            return meta, code
    return None, None


def active_versions(slot_name: str) -> list[dict[str, Any]]:
    return [meta for meta in all_versions(slot_name, include_retired=False) if meta.get("status") == ACTIVE]


def pending_versions(slot_name: str) -> list[dict[str, Any]]:
    return [meta for meta in all_versions(slot_name, include_retired=False) if meta.get("status") == PENDING]


def next_version_id(slot_name: str) -> str:
    numbers = [version_number(str(meta.get("id"))) for meta in all_versions(slot_name)]
    return f"v{max(numbers, default=0) + 1}"


def find_duplicate(slot_name: str, code_hash: str) -> dict[str, Any] | None:
    """The stored version (retired ones included) with the same canonical AST hash."""
    for meta in all_versions(slot_name):
        if meta.get("hash") == code_hash:
            return meta
    return None


def add_version(slot_name: str, code: str, *, parent: str | None, rationale: str = "", source: str = "ai",
                status: str = PENDING, behaviour: dict[str, str] | None = None, extra: dict[str, Any] | None = None
                ) -> dict[str, Any]:
    """Store a new version (no duplicate check here: :func:`samcloud.assistant.scripts.tournament.propose_version`
    does it); returns its meta."""
    with store._locked():
        version_id = next_version_id(slot_name)
        meta = {"id": version_id, "slot": slot_name, "parent": parent or V0, "created": store.now_iso(),
                "rationale": store.sanitize_purpose(rationale), "source": str(source or "ai")[:40],
                "hash": ast_hash(code), "behaviour": dict(behaviour or {}), "status": status, "gate": {},
                "retired_at": None, "retired_reason": ""}
        if extra:
            meta.update(extra)
        store._write_text(slot_dir(slot_name) / f"{version_id}.py", normalize_code(code) + "\n")
        _write_json(slot_dir(slot_name) / f"{version_id}.json", meta)
        return meta


def update_version(slot_name: str, version_id: str, **changes: Any) -> dict[str, Any] | None:
    with store._locked():
        path = slot_dir(slot_name) / f"{version_id}.json"
        meta = _read_json(path)
        if meta is None:
            return None
        meta.update(changes)
        _write_json(path, meta)
        return meta


# -------------------------------------------------------------------------------------------------------- ledger
def append_ledger(slot_name: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with store._locked():
        path = ledger_path(slot_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), default=str) + "\n")


def read_ledger(slot_name: str) -> list[dict[str, Any]]:
    try:
        lines = ledger_path(slot_name).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def version_stats(slot_name: str, rows: list[dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """``{version: {"runs", "wins", "crashes", "mean_delta", "mean_realism", "mean_hygiene", "negative_share",
    "projects", "last_used"}}`` from the ledger (one ledger row = one run of one version on one project)."""
    rows = read_ledger(slot_name) if rows is None else rows
    stats: dict[str, dict[str, Any]] = {}
    for row in rows:
        version = str(row.get("version") or "")
        if not version:
            continue
        entry = stats.setdefault(version, {"runs": 0, "wins": 0, "crashes": 0, "deltas": [], "realism": [], "hygiene": [],
                                           "projects": set(), "last_used": ""})
        entry["runs"] += 1
        entry["wins"] += 1 if row.get("win") else 0
        entry["crashes"] += 0 if row.get("ok", True) else 1
        for key, name in (("deltas", "delta_total"), ("realism", "delta_realism"), ("hygiene", "delta_hygiene")):
            value = _num(row.get(name))
            if value is not None:
                entry[key].append(value)
        if row.get("project"):
            entry["projects"].add(str(row["project"]))
        entry["last_used"] = max(entry["last_used"], str(row.get("at") or ""))
    out: dict[str, dict[str, Any]] = {}
    for version, entry in stats.items():
        deltas = entry["deltas"]
        out[version] = {
            "runs": entry["runs"], "wins": entry["wins"], "crashes": entry["crashes"],
            "mean_delta": round(sum(deltas) / len(deltas), 4) if deltas else None,
            "mean_realism": round(sum(entry["realism"]) / len(entry["realism"]), 4) if entry["realism"] else None,
            "mean_hygiene": round(sum(entry["hygiene"]) / len(entry["hygiene"]), 4) if entry["hygiene"] else None,
            "negative_share": round(sum(1 for value in deltas if value < -EPS) / len(deltas), 4) if deltas else 0.0,
            "projects": len(entry["projects"]), "last_used": entry["last_used"],
        }
    return out


def _rank(stats: dict[str, Any]) -> tuple[float, float, float]:
    runs = max(1, int(stats.get("runs") or 0))
    return (float(stats.get("wins") or 0) / runs, float(stats.get("mean_delta") or 0.0), float(stats.get("wins") or 0))


def best_version(slot_name: str, stats: dict[str, dict[str, Any]] | None = None) -> str:
    """The best active version of a slot (most wins per run, then the mean delta); ``v0`` when no stored version has
    ever won."""
    stats = version_stats(slot_name) if stats is None else stats
    best, best_rank = V0, (0.0, 0.0, 0.0)
    for meta in active_versions(slot_name):
        version = str(meta["id"])
        entry = stats.get(version) or {}
        if int(entry.get("wins") or 0) <= 0:
            continue
        rank = _rank(entry)
        if rank > best_rank or (rank == best_rank and version_number(version) < version_number(best)):
            best, best_rank = version, rank
    return best


# ---------------------------------------------------------------------------------------------------- retiring
def retire_decisions(slot_name: str, settings: ScriptSettings | None = None) -> list[dict[str, Any]]:
    """What the retire rule would do now: ``[{"version", "reason", "stats"}]`` (no change).

    * a version with >= ``scripts_retire_min_runs`` runs and 0 wins, or with a negative mean delta on at least
      ``scripts_retire_negative_share`` of its runs, retires;
    * while more than ``scripts_slot_max_active`` versions are active, the worst proven one (>= min runs) retires;
    * the best version is never retired (and v0 is no file)."""
    settings = settings or load_script_settings()
    stats = version_stats(slot_name)
    best = best_version(slot_name, stats)
    min_runs = max(1, int(settings.scripts_retire_min_runs))
    active = active_versions(slot_name)
    decisions: list[dict[str, Any]] = []
    chosen: set[str] = set()
    for meta in active:
        version = str(meta["id"])
        entry = stats.get(version) or {"runs": 0, "wins": 0}
        if version == best or int(entry.get("runs") or 0) < min_runs:
            continue
        mean = _num(entry.get("mean_delta"))
        if int(entry.get("wins") or 0) == 0:
            reason = f"0 wins in {entry['runs']} runs"
        elif mean is not None and mean < -EPS and float(entry.get("negative_share") or 0.0) >= settings.scripts_retire_negative_share:
            reason = f"consistently worse: mean delta {mean:+.3f}, negative in {float(entry['negative_share']):.0%} of {entry['runs']} runs"
        else:
            continue
        decisions.append({"version": version, "reason": reason, "stats": entry})
        chosen.add(version)
    left = [meta for meta in active if str(meta["id"]) not in chosen]
    cap = max(1, int(settings.scripts_slot_max_active))
    if len(left) > cap:
        proven = [meta for meta in left if str(meta["id"]) != best
                  and int((stats.get(str(meta["id"])) or {}).get("runs") or 0) >= min_runs]
        proven.sort(key=lambda meta: _rank(stats.get(str(meta["id"])) or {}))
        for meta in proven[: len(left) - cap]:
            version = str(meta["id"])
            decisions.append({"version": version, "reason": f"more than {cap} active versions: worst proven one",
                              "stats": stats.get(version) or {}})
    return decisions


def retire(slot_name: str, *, settings: ScriptSettings | None = None, dry_run: bool = False) -> list[dict[str, Any]]:
    """Apply :func:`retire_decisions`: move ``vN.py`` / ``vN.json`` to ``<slot>/retired/`` with the reason in the
    meta (``dry_run`` only reports).  Never deletes anything."""
    decisions = retire_decisions(slot_name, settings)
    if dry_run or not decisions:
        return decisions
    with store._locked():
        target = retired_dir(slot_name)
        target.mkdir(parents=True, exist_ok=True)
        for decision in decisions:
            version = decision["version"]
            source = slot_dir(slot_name)
            meta = _read_json(source / f"{version}.json")
            if meta is None:
                continue
            meta.update({"status": RETIRED, "retired_at": store.now_iso(), "retired_reason": decision["reason"],
                         "retired_stats": decision.get("stats") or {}})
            _write_json(source / f"{version}.json", meta)
            for suffix in (".py", ".json"):
                path = source / f"{version}{suffix}"
                if path.is_file():
                    os.replace(path, target / path.name)
            decision["moved_to"] = str(target)
    return decisions


# ---------------------------------------------------------------------------------------------------- evidence
def save_evidence(slot_name: str, project_hash: str, evidence: dict[str, Any], *, holdout: bool = False) -> None:
    payload = {"slot": slot_name, "project": project_hash, "at": store.now_iso(), "holdout": bool(holdout),
               "evidence": evidence}
    try:
        _write_json(evidence_path(slot_name, project_hash), payload)
    except (OSError, ValueError) as error:
        LOGGER.debug("evidence of %s not cached: %s", slot_name, error)


def load_evidence(slot_name: str, project_hash: str) -> dict[str, Any] | None:
    """The cached record ``{"slot", "project", "at", "holdout", "evidence"}`` (``evidence`` None = no focus there)."""
    try:
        return _read_json(evidence_path(slot_name, project_hash))
    except ValueError:
        return None


def slot_summary(slot_name: str) -> dict[str, Any]:
    """Counts and stats of one slot for reports (no code)."""
    stats = version_stats(slot_name)
    metas = all_versions(slot_name)
    by_status: dict[str, int] = {}
    for meta in metas:
        by_status[str(meta.get("status"))] = by_status.get(str(meta.get("status")), 0) + 1
    return {"slot": slot_name, "best": best_version(slot_name, stats), "versions": by_status,
            "stats": stats, "lineage": {str(meta["id"]): meta.get("parent") for meta in metas}}


# ----------------------------------------------------------------------------------------------- user feedback
FEEDBACK = "feedback.jsonl"


def feedback_path(slot_name: str) -> Path:
    return slot_dir(slot_name) / FEEDBACK


def slots_for_edit(kind: str, ops: list[Any], rows: list[dict[str, Any]] | None = None) -> list[str]:
    """The ops slots a chat edit belongs to: every op is allowed in the slot and, when element rows are given, at least
    one of them is a focus element of the slot.  Without rows only an unambiguous match counts (one slot)."""
    from samcloud.assistant.scripts.slots import OPS, slots_for

    names = [str(op.get("op") if isinstance(op, dict) else getattr(op, "op", "") or "") for op in list(ops or [])]
    names = [name for name in names if name]
    if not names:
        return []
    candidates = [item for item in slots_for(str(kind or "indoor"), OPS) if item.ops and all(item.allows(n) for n in names)]
    if rows:
        chosen = [item.name for item in candidates if any(item.selects(row) for row in rows if isinstance(row, dict))]
        return chosen
    return [candidates[0].name] if len(candidates) == 1 else []


def record_feedback(slot_name: str, *, positive: bool, kind: str = "", project: str = "", edit_id: str = "",
                    ops: list[str] | None = None, source: str = "user_chat") -> dict[str, Any] | None:
    """Store the user's verdict on an applied edit of this slot (``positive``: "better", else "not better") in
    ``<slot>/feedback.jsonl`` -- a signal for the harvest next to the ledger (the ledger and the version stats stay
    untouched).  Returns the row, None for an unknown slot or when it could not be written; never raises."""
    if slot_name not in SLOTS:
        return None
    row = {"at": store.now_iso(), "slot": slot_name, "signal": 1 if positive else -1, "source": str(source)[:40],
           "kind": str(kind or ""), "project": str(project or "")[:64], "edit": str(edit_id or "")[:64],
           "ops": [str(item) for item in (ops or [])][:12]}
    try:
        with store._locked():
            path = feedback_path(slot_name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    except OSError as error:
        LOGGER.info("feedback of %s not stored: %s", slot_name, error)
        return None
    return row


def feedback_stats(slot_name: str) -> dict[str, int]:
    """``{"positive", "negative"}`` user verdicts stored for a slot."""
    counts = {"positive": 0, "negative": 0}
    try:
        lines = feedback_path(slot_name).read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return counts
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            counts["positive" if int(row.get("signal") or 0) > 0 else "negative"] += 1
    return counts


__all__ = ["ACTIVE", "PENDING", "REJECTED", "RETIRED", "active_versions", "add_version", "all_versions", "append_ledger",
           "ast_hash", "behaviour_hash", "best_version", "feedback_stats", "find_duplicate", "load_evidence", "load_version",
           "next_version_id", "pending_versions", "read_ledger", "record_feedback", "retire", "retire_decisions", "save_evidence",
           "slot_dir", "slot_summary", "slots_for_edit", "update_version", "version_stats"]
