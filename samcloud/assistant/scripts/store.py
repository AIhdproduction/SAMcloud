# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Candidate store of agent scripts, the auto-adoption rule, the shipped library and the export to the repository.

Layout (local, per installation; ``knowledge_dir()`` = ``%APPDATA%/SAMcloud/ai_knowledge``, env override
``SAMCLOUD_AI_KNOWLEDGE_DIR``)::

    <knowledge_dir>/scripts/candidates/<id>/script.py   the normalised source
    <knowledge_dir>/scripts/candidates/<id>/meta.json   name, purpose, kind, hash, status, runs, versions ...

Shipped library (repository): ``samcloud/assistant/scripts_library/<kind>/<name>/{script.py, meta.json}``.  Library
scripts are mirrored into the local store as ``adopted`` (source ``library``) the first time they are needed, so their
local runs are counted and a script that keeps failing on this installation is retired here.

Nothing is ever deleted: a script that fails is marked ``retired`` in its meta.
"""

from __future__ import annotations

import contextlib
import difflib
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from samcloud.assistant.scripts.checker import check_code, normalize_code
from samcloud.assistant.scripts.config import ScriptSettings, load_script_settings

LOGGER = logging.getLogger(__name__)

STATUS_CANDIDATE = "candidate"
STATUS_ADOPTED = "adopted"
STATUS_RETIRED = "retired"
KINDS = ("indoor", "outdoor")
LIBRARY_DIR = Path(__file__).resolve().parent.parent / "scripts_library"
NAME_MAX = 40
PURPOSE_MAX = 400
SIMILAR_RATIO = 0.85
MAX_RUNS_KEPT = 200
MAX_SCHEMA_CHARS = 4000
EPS = 1e-9


# ------------------------------------------------------------------------------------------------------------ paths
def knowledge_dir() -> Path:
    """``knowledge_dir()`` of :mod:`samcloud.assistant.knowledge.paths` when it exists, else the same rule here."""
    try:
        from samcloud.assistant.knowledge.paths import knowledge_dir as shared  # type: ignore[import-not-found]

        return Path(shared())
    except Exception:  # noqa: BLE001 - the knowledge package may not exist yet
        pass
    override = os.environ.get("SAMCLOUD_AI_KNOWLEDGE_DIR")
    if override and override.strip():
        return Path(override.strip())
    from samcloud.core import secretfile

    return secretfile.config_dir() / "ai_knowledge"


def scripts_dir() -> Path:
    return knowledge_dir() / "scripts"


def candidates_dir() -> Path:
    return scripts_dir() / "candidates"


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ------------------------------------------------------------------------------------------------- names, schemas
def sanitize_name(name: Any) -> str:
    """snake_case tool-safe name (``[a-z][a-z0-9_]*``, at most 40 characters); ``"script"`` when empty."""
    text = re.sub(r"[^a-z0-9_]+", "_", str(name or "").strip().lower())
    text = re.sub(r"_+", "_", text).strip("_")
    if text.startswith("script_"):
        text = text[len("script_"):]
    if not text or not text[0].isalpha():
        text = ("s_" + text).strip("_") if text else "script"
    return text[:NAME_MAX].rstrip("_") or "script"


def sanitize_purpose(purpose: Any) -> str:
    text = " ".join(str(purpose or "").split())
    return text[:PURPOSE_MAX]


def sanitize_schema(schema: Any) -> dict[str, Any]:
    """A JSON schema of ``type: object`` for an adopted script's parameters (default: no parameters)."""
    default = {"type": "object", "properties": {}, "additionalProperties": True}
    if not isinstance(schema, dict):
        return default
    try:
        text = json.dumps(schema, ensure_ascii=False)
    except (TypeError, ValueError):
        return default
    if len(text) > MAX_SCHEMA_CHARS:
        return default
    if schema.get("type") not in (None, "object"):
        return default
    clean = json.loads(text)
    clean["type"] = "object"
    if not isinstance(clean.get("properties"), dict):
        clean["properties"] = {}
    return clean


def candidate_id(kind: str, name: str, code_hash: str) -> str:
    return f"{kind}_{name}_{code_hash[:10]}"


# ---------------------------------------------------------------------------------------------- locking, json io
_LOCAL = threading.local()


@contextlib.contextmanager
def _locked() -> Iterator[None]:
    """A cross-process lock on ``scripts/.lock`` (the lock file itself is kept); re-entrant per thread, best effort,
    never raises."""
    depth = getattr(_LOCAL, "depth", 0)
    if depth:
        _LOCAL.depth = depth + 1
        try:
            yield
        finally:
            _LOCAL.depth -= 1
        return
    _LOCAL.depth = 1
    handle = None
    try:
        scripts_dir().mkdir(parents=True, exist_ok=True)
        handle = open(scripts_dir() / ".lock", "a+b")  # noqa: SIM115 - closed in finally
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            for _ in range(50):
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
        else:  # pragma: no cover - POSIX only
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    except Exception as error:  # noqa: BLE001
        LOGGER.debug("script store: no lock: %s", error)
    try:
        yield
    finally:
        _LOCAL.depth = 0
        if handle is not None:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            handle.close()


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    _write_text(path, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=False) + "\n")


# ------------------------------------------------------------------------------------------------------ candidates
def load_meta(script_id: str) -> dict[str, Any] | None:
    if not re.fullmatch(r"[a-z0-9_]{1,80}", str(script_id or "")):
        return None
    return _read_json(candidates_dir() / script_id / "meta.json")


def load_code(script_id: str) -> str | None:
    if not re.fullmatch(r"[a-z0-9_]{1,80}", str(script_id or "")):
        return None
    try:
        return (candidates_dir() / script_id / "script.py").read_text(encoding="utf-8")
    except OSError:
        return None


def save_meta(meta: dict[str, Any]) -> None:
    _write_json(candidates_dir() / str(meta["id"]) / "meta.json", meta)


def all_metas(kind: str | None = None) -> list[dict[str, Any]]:
    """Every local script meta (optionally of one kind), oldest first."""
    root = candidates_dir()
    if not root.is_dir():
        return []
    metas = []
    for path in sorted(root.iterdir()):
        meta = _read_json(path / "meta.json") if path.is_dir() else None
        if meta and (kind is None or meta.get("kind") == kind):
            metas.append(meta)
    metas.sort(key=lambda item: (str(item.get("created") or ""), int(item.get("version") or 1)))
    return metas


def _similar(a: str, b: str) -> bool:
    a, b = a.strip().lower(), b.strip().lower()
    if not a or not b:
        return False
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= SIMILAR_RATIO


def _previous_version(kind: str, name: str, purpose: str) -> dict[str, Any] | None:
    """The newest existing script of ``kind`` with the same / a near-duplicate name or purpose."""
    found = None
    for meta in all_metas(kind):
        if _similar(str(meta.get("name") or ""), name) or _similar(str(meta.get("purpose") or ""), purpose):
            if found is None or int(meta.get("version") or 1) >= int(found.get("version") or 1):
                found = meta
    return found


def new_meta(script_id: str, *, kind: str, name: str, purpose: str, code_hash: str, params_schema: Any,
             source: str = "agent", status: str = STATUS_CANDIDATE) -> dict[str, Any]:
    return {
        "id": script_id, "name": name, "purpose": purpose, "kind": kind, "hash": code_hash, "created": now_iso(),
        "status": status, "source": source, "params_schema": sanitize_schema(params_schema), "version": 1,
        "previous": None, "next": [], "runs": [], "consecutive_failures": 0, "adopted_at": None,
        "retired_at": None, "retired_reason": "", "last_errors": [], "calls_total": 0,
    }


def register_candidate(kind: str, name: str, purpose: str, code: str, params_schema: Any = None, *,
                       source: str = "agent", allow_new: bool = True) -> tuple[dict[str, Any] | None, str]:
    """Find or create the candidate of ``code`` (statically checked by the caller).

    Returns ``(meta, "")``, ``(meta, "existing")`` for identical code, or ``(None, reason)`` when not stored (new
    candidates not allowed this run).  Identical code (normalised hash) is always the same candidate; a near-duplicate
    name / purpose becomes a new version linked to the previous one.
    """
    check = check_code(code)
    normalized = check.normalized or normalize_code(code)
    code_hash = check.code_hash or ""
    if not code_hash:
        import hashlib

        code_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    name = sanitize_name(name)
    purpose = sanitize_purpose(purpose)
    with _locked():
        for meta in all_metas(kind):
            if meta.get("hash") == code_hash:
                return meta, "existing"
        if not allow_new:
            return None, "limit of new scripts per review reached"
        script_id = candidate_id(kind, name, code_hash)
        meta = new_meta(script_id, kind=kind, name=name, purpose=purpose, code_hash=code_hash,
                        params_schema=params_schema, source=source)
        previous = _previous_version(kind, name, purpose)
        if previous is not None:
            meta["version"] = int(previous.get("version") or 1) + 1
            meta["previous"] = previous["id"]
            following = list(previous.get("next") or [])
            if script_id not in following:
                following.append(script_id)
            previous["next"] = following
            save_meta(previous)
        _write_text(candidates_dir() / script_id / "script.py", normalized + "\n")
        save_meta(meta)
        return meta, ""


# ---------------------------------------------------------------------------------------------------------- library
def library_entries(kind: str | None = None) -> list[dict[str, Any]]:
    """Shipped library scripts: ``[{"kind", "name", "dir", "code", "meta"}]`` (statically valid ones only)."""
    entries = []
    root = LIBRARY_DIR
    if not root.is_dir():
        return entries
    for kind_dir in sorted(root.iterdir()):
        if not kind_dir.is_dir() or kind_dir.name not in KINDS or (kind and kind_dir.name != kind):
            continue
        for script_dir in sorted(kind_dir.iterdir()):
            code_path = script_dir / "script.py"
            if not script_dir.is_dir() or not code_path.is_file():
                continue
            try:
                code = code_path.read_text(encoding="utf-8")
            except OSError:
                continue
            if not check_code(code).ok:
                LOGGER.warning("script library: %s/%s fails the static check and is ignored", kind_dir.name,
                               script_dir.name)
                continue
            entries.append({"kind": kind_dir.name, "name": script_dir.name, "dir": script_dir, "code": code,
                            "meta": _read_json(script_dir / "meta.json") or {}})
    return entries


def sync_library(kind: str | None = None) -> None:
    """Mirror the shipped library scripts into the local store as adopted (keeps a local ``retired`` status)."""
    try:
        entries = library_entries(kind)
    except Exception as error:  # noqa: BLE001
        LOGGER.debug("script library: %s", error)
        return
    for entry in entries:
        lib_meta = entry["meta"]
        try:
            meta, state = register_candidate(entry["kind"], lib_meta.get("name") or entry["name"],
                                             lib_meta.get("purpose") or "", entry["code"],
                                             lib_meta.get("params_schema"), source="library")
        except Exception as error:  # noqa: BLE001
            LOGGER.debug("script library: %s: %s", entry["name"], error)
            continue
        if meta is None:
            continue
        if meta.get("status") == STATUS_CANDIDATE:
            with _locked():
                current = load_meta(meta["id"]) or meta
                if current.get("status") == STATUS_CANDIDATE:
                    current["status"] = STATUS_ADOPTED
                    current["source"] = "library"
                    current["adopted_at"] = current.get("adopted_at") or now_iso()
                    if isinstance(lib_meta.get("params_schema"), dict):
                        current["params_schema"] = sanitize_schema(lib_meta.get("params_schema"))
                    save_meta(current)


def adopted_scripts(kind: str) -> list[dict[str, Any]]:
    """Adopted scripts of ``kind`` (library + local), the newest adopted version per name."""
    sync_library(kind)
    best: dict[str, dict[str, Any]] = {}
    for meta in all_metas(kind):
        if meta.get("status") != STATUS_ADOPTED:
            continue
        name = str(meta.get("name") or "")
        current = best.get(name)
        if current is None or (int(meta.get("version") or 1), str(meta.get("adopted_at") or "")) >= \
                (int(current.get("version") or 1), str(current.get("adopted_at") or "")):
            best[name] = meta
    return [best[name] for name in sorted(best)]


# --------------------------------------------------------------------------------------------- adoption / retiring
def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def adoption_check(meta: dict[str, Any], settings: ScriptSettings | None = None) -> tuple[bool, list[str]]:
    """``(adopt, reasons it is not adopted yet)`` for a candidate under the rule of ``config/ai_assistant.yaml``:

    * ran on >= ``scripts_min_projects`` distinct projects (runs with a before and after score);
    * every such run had >= 1 QA-accepted edit or a measurement the agent used;
    * score after >= before on every such run, and the mean delta > ``scripts_min_mean_delta``;
    * QA rejections < ``scripts_max_reject_ratio`` of the proposed (accepted + rejected) edits;
    * no crash or timeout in the last ``scripts_crash_window`` runs.
    """
    settings = settings or load_script_settings()
    runs = [run for run in meta.get("runs") or [] if isinstance(run, dict)]
    scored = [run for run in runs if _num(run.get("score_before")) is not None and _num(run.get("score_after")) is not None]
    reasons: list[str] = []
    projects = {str(run.get("project")) for run in scored if run.get("project")}
    if len(projects) < max(1, settings.scripts_min_projects):
        reasons.append(f"ran on {len(projects)} of {settings.scripts_min_projects} projects")
    unused = [run for run in scored if int(run.get("accepted") or 0) < 1 and not run.get("used")]
    if unused:
        reasons.append(f"{len(unused)} run(s) without an accepted edit or a used measurement")
    regressions = [run for run in scored if _num(run["score_after"]) < _num(run["score_before"]) - EPS]
    if regressions:
        reasons.append(f"{len(regressions)} run(s) with a lower score afterwards")
    if scored:
        mean = sum(_num(run["score_after"]) - _num(run["score_before"]) for run in scored) / len(scored)
        if not mean > settings.scripts_min_mean_delta:
            reasons.append(f"mean score delta {mean:.3f} is not above {settings.scripts_min_mean_delta:g}")
    else:
        reasons.append("no run with a before / after score")
    accepted = sum(int(run.get("accepted") or 0) for run in runs)
    rejected = sum(int(run.get("rejected") or 0) for run in runs)
    if accepted + rejected and not rejected / (accepted + rejected) < settings.scripts_max_reject_ratio:
        reasons.append(f"QA rejected {rejected} of {accepted + rejected} edits")
    window = runs[-max(1, settings.scripts_crash_window):]
    if any(run.get("crashed") for run in window):
        reasons.append(f"crashed or timed out in the last {len(window)} runs")
    return not reasons, reasons


def _usage_numbers(usage: dict[str, Any]) -> dict[str, Any]:
    def count(key: str) -> int:
        try:
            return max(0, int(usage.get(key) or 0))
        except (TypeError, ValueError):
            return 0

    calls, ok_calls, errors, timeouts = count("calls"), count("ok_calls"), count("errors"), count("timeouts")
    used = usage.get("used")
    if used is None:
        used = bool(usage.get("results"))
    return {"calls": calls, "ok_calls": ok_calls, "errors": errors, "timeouts": timeouts,
            "proposed": count("proposed"), "accepted": count("accepted"), "rejected": count("rejected"),
            "used": bool(used), "crashed": errors + timeouts > 0,
            "error": str(usage.get("last_error") or "")[:300]}


def record_outcome(project_hash: str, kind: str, used_scripts: dict[str, dict[str, Any]], score_before: Any,
                   score_after: Any, *, settings: ScriptSettings | None = None) -> list[str]:
    """Append one run per used script, retire failing ones and adopt the ones that satisfy the rule; returns the ids
    adopted in this call.  Never raises."""
    settings = settings or load_script_settings()
    adopted: list[str] = []
    before, after = _num(score_before), _num(score_after)
    for script_id, usage in (used_scripts or {}).items():
        try:
            with _locked():
                meta = load_meta(str(script_id))
                if meta is None or (meta.get("kind") and meta.get("kind") != kind):
                    continue
                numbers = _usage_numbers(usage if isinstance(usage, dict) else {})
                if numbers["calls"] == 0 and not numbers["crashed"]:
                    continue
                run = {"project": str(project_hash or "")[:64], "at": now_iso(), **numbers,
                       "score_before": before, "score_after": after,
                       "delta": None if before is None or after is None else round(after - before, 4)}
                runs = [item for item in meta.get("runs") or [] if isinstance(item, dict)]
                runs.append(run)
                meta["runs"] = runs[-MAX_RUNS_KEPT:]
                meta["calls_total"] = int(meta.get("calls_total") or 0) + numbers["calls"]
                if numbers["crashed"]:
                    meta["consecutive_failures"] = int(meta.get("consecutive_failures") or 0) + 1
                    if numbers["error"]:
                        meta["last_errors"] = (list(meta.get("last_errors") or []) + [numbers["error"]])[-5:]
                else:
                    meta["consecutive_failures"] = 0
                status = meta.get("status")
                limit = max(1, settings.scripts_retire_after_failures)
                if status != STATUS_RETIRED and int(meta["consecutive_failures"]) >= limit:
                    meta["status"] = STATUS_RETIRED
                    meta["retired_at"] = now_iso()
                    meta["retired_reason"] = f"{meta['consecutive_failures']} consecutive failed runs"
                elif status == STATUS_CANDIDATE and settings.scripts_auto_adopt:
                    ok, reasons = adoption_check(meta, settings)
                    meta["adoption_pending"] = reasons
                    if ok:
                        meta["status"] = STATUS_ADOPTED
                        meta["adopted_at"] = now_iso()
                        meta["adoption_pending"] = []
                        adopted.append(str(meta["id"]))
                save_meta(meta)
        except Exception as error:  # noqa: BLE001 - outcome bookkeeping never breaks a review
            LOGGER.warning("script outcome for %s not recorded: %s", script_id, error)
    return adopted


def mark_retired(script_id: str, reason: str) -> bool:
    """Mark a script retired (it stays on disk)."""
    with _locked():
        meta = load_meta(script_id)
        if meta is None:
            return False
        meta["status"] = STATUS_RETIRED
        meta["retired_at"] = now_iso()
        meta["retired_reason"] = str(reason or "")[:200]
        save_meta(meta)
    return True


def script_stats() -> dict[str, Any]:
    """Counts for the settings card: ``{"indoor": {"candidate": n, "adopted": n, "retired": n}, "outdoor": ...}``."""
    try:
        sync_library()
    except Exception:  # noqa: BLE001
        pass
    stats: dict[str, Any] = {kind: {STATUS_CANDIDATE: 0, STATUS_ADOPTED: 0, STATUS_RETIRED: 0} for kind in KINDS}
    for meta in all_metas():
        kind = str(meta.get("kind") or "")
        status = str(meta.get("status") or "")
        if kind in stats and status in stats[kind]:
            stats[kind][status] += 1
    stats["library"] = len(library_entries())
    return stats


def script_counts() -> dict[str, int]:
    """Totals over both kinds for the settings card: ``{"candidate": n, "adopted": n, "retired": n}``."""
    stats = script_stats()
    return {status: sum(int(stats[kind][status]) for kind in KINDS)
            for status in (STATUS_CANDIDATE, STATUS_ADOPTED, STATUS_RETIRED)}


def list_scripts(kind: str | None = None) -> list[dict[str, Any]]:
    """Short summaries for a UI list (no code, no project hashes)."""
    rows = []
    for meta in all_metas(kind):
        runs = [run for run in meta.get("runs") or [] if isinstance(run, dict)]
        deltas = [run["delta"] for run in runs if _num(run.get("delta")) is not None]
        rows.append({"id": meta.get("id"), "name": meta.get("name"), "purpose": meta.get("purpose"),
                     "kind": meta.get("kind"), "status": meta.get("status"), "source": meta.get("source"),
                     "version": meta.get("version"), "runs": len(runs),
                     "projects": len({run.get("project") for run in runs if run.get("project")}),
                     "mean_delta": round(sum(deltas) / len(deltas), 3) if deltas else None,
                     "pending": list(meta.get("adoption_pending") or [])})
    return rows


# ------------------------------------------------------------------------------------------------- export, scrubbing
_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:[\\/][^\s'\"<>|]*"),
    re.compile(r"\\\\[^\s'\"<>|]+"),
    re.compile(r"(?<![\w.])/(?:home|Users|mnt|media|var|tmp|opt|srv|data|root|etc)/[^\s'\"<>|]*"),
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    re.compile(r"\b[0-9a-f]{16,}\b"),
)
REDACTED = "<redacted>"


def _private_tokens() -> list[str]:
    """Words that must not leave the installation: project folder names, the user name, the home folder name."""
    tokens: set[str] = set()
    for key in ("USERNAME", "USER", "LOGNAME"):
        value = os.environ.get(key)
        if value and len(value) >= 3:
            tokens.add(value)
    try:
        tokens.add(Path.home().name)
    except (RuntimeError, OSError):
        pass
    try:
        from samcloud.core.paths import PROJECTS_DIRECTORY

        if PROJECTS_DIRECTORY.is_dir():
            for item in PROJECTS_DIRECTORY.iterdir():
                if item.is_dir() and len(item.name) >= 4 and not item.name.startswith(("_", ".")):
                    tokens.add(item.name)
    except Exception:  # noqa: BLE001
        pass
    return sorted((token for token in tokens if token and len(token) >= 3), key=len, reverse=True)


def scrub_text(text: str, tokens: list[str] | None = None) -> str:
    """``text`` with paths, e-mail addresses, long hashes and private words (project / user names) redacted."""
    result = str(text or "")
    for pattern in _PATH_PATTERNS:
        result = pattern.sub(REDACTED, result)
    for token in tokens if tokens is not None else _private_tokens():
        result = re.sub(re.escape(token), REDACTED, result, flags=re.IGNORECASE)
    return result


def exportable_code(code: str, tokens: list[str] | None = None) -> tuple[str | None, str]:
    """``(normalised code, "")`` when the code carries nothing private, else ``(None, reason)``.

    Comments are dropped by the normalisation; a string constant that would be scrubbed, or a numeric constant of
    100 000 or more (absolute coordinates), makes the script project specific and blocks the export."""
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, "does not parse"
    tokens = _private_tokens() if tokens is None else tokens
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) and scrub_text(node.value, tokens) != node.value:
                return None, f"line {node.lineno}: a string constant contains a path, address or private name"
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool) and abs(node.value) >= 100000:
                return None, f"line {node.lineno}: a large numeric constant (absolute coordinate?)"
    return ast.unparse(tree), ""


def export_library_dir() -> Path:
    """Where the export writes: the shipped library, or (inside a test run without ``SAMCLOUD_AI_SCRIPTS_LIBRARY_DIR``)
    a temp folder, so a test never changes the shipped files.  The env variable overrides both."""
    override = str(os.environ.get("SAMCLOUD_AI_SCRIPTS_LIBRARY_DIR") or "").strip()
    if override:
        return Path(override)
    if os.environ.get("PYTEST_CURRENT_TEST"):
        import tempfile

        return Path(tempfile.gettempdir()) / f"samcloud_scripts_library_pytest_{os.getpid()}"
    return LIBRARY_DIR


def _export_schema(schema: Any, tokens: list[str]) -> dict[str, Any]:
    """The parameter schema, or the empty default when its texts carry anything private."""
    clean = sanitize_schema(schema)
    text = json.dumps(clean, ensure_ascii=False)
    return clean if scrub_text(text, tokens) == text else sanitize_schema(None)


def export_adopted(library_dir: Path | None = None) -> list[Path]:
    """Write every adopted script (newest version per kind + name) to the repository library, scrubbed; returns the
    written files.  Scripts that carry private content are skipped (logged)."""
    target_root = Path(library_dir) if library_dir is not None else export_library_dir()
    tokens = _private_tokens()
    written: list[Path] = []
    for kind in KINDS:
        for meta in adopted_scripts(kind):
            code = load_code(str(meta.get("id")))
            if not code:
                continue
            clean, reason = exportable_code(code, tokens)
            if clean is None:
                LOGGER.info("script %s not exported: %s", meta.get("name"), reason)
                continue
            if not check_code(clean).ok:
                continue
            runs = [run for run in meta.get("runs") or [] if isinstance(run, dict)]
            deltas = [float(run["delta"]) for run in runs if _num(run.get("delta")) is not None]
            name = sanitize_name(meta.get("name"))
            export_meta = {
                "name": name,
                "purpose": scrub_text(str(meta.get("purpose") or ""), tokens),
                "kind": kind,
                "hash": check_code(clean).code_hash,
                "params_schema": _export_schema(meta.get("params_schema"), tokens),
                "version": int(meta.get("version") or 1),
                "adopted": str(meta.get("adopted_at") or "")[:10],
                "status": STATUS_ADOPTED,
                "stats": {
                    "projects": len({run.get("project") for run in runs if run.get("project")}),
                    "runs": len(runs),
                    "mean_delta": round(sum(deltas) / len(deltas), 3) if deltas else None,
                    "accepted_edits": sum(int(run.get("accepted") or 0) for run in runs),
                    "rejected_edits": sum(int(run.get("rejected") or 0) for run in runs),
                },
            }
            script_dir = target_root / kind / name
            _write_text(script_dir / "script.py", clean + "\n")
            _write_json(script_dir / "meta.json", export_meta)
            written.extend([script_dir / "script.py", script_dir / "meta.json"])
    return written
