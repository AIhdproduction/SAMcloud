# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Self-learned tools of the AI review: object types the model defines, proves and reuses (plus the script store).

The models are not limited to SAMcloud's fixed tools.  Scripts already have their store, sandbox and adoption rule
(:mod:`samcloud.assistant.scripts`: ``run_script``, candidate -> adopted after proven runs, retired on failures, export
for the repository).  This module adds the second kind of learned tool and the shared bookkeeping:

* **Object types** (parametric families): a name, a category, an IFC class (whitelist of
  :mod:`samcloud.assistant.edits_custom`), parameters with bounds and a recipe = a composition of the primitives of
  ``add_custom_element`` whose numbers may be expressions over the parameters (``"w"``, ``"h - 0.05"``,
  ``"2 * d / 3"``: numbers, parameter names, + - * / and brackets, nothing else).  ``define_object_type`` defines one in
  a review, ``place_object_type`` builds an ``add_custom_element`` op from it; the op passes the QA gate, the hard
  vetoes, the photo / depth acceptance and the score guard like every edit.
* **Proving** (:meth:`LearnedTools.finish`): a type counts as proven in a run when its placed elements are still in the
  model at the end (none taken back by the guard), none of their photo / depth rows was vetoed and the review's score
  did not fall.  Metrics per run: project hash, domain, placed, kept, taken back, score delta, seconds.
* **Library** (data, never package code; default ``<knowledge dir>/learned_tools``, setting ``review_learned_dir``):
  ``types/<id>/entry.json`` (the definition) + ``manifest.json`` (hash, status ``candidate`` | ``trusted`` |
  ``retired``, version, origin: model, project hash, date; runs with metrics; merged duplicates).  A proven new type
  is stored as ``candidate``; ``trusted`` after ``review_learned_trusted_after`` (2) proven runs on distinct projects;
  ``retired`` after ``review_learned_retire_after`` (2) runs whose elements were taken back.  The same definition
  (same hash) is one entry; the same name with another definition is a new version.  No person names, no images: the
  project is a hash, texts are scrubbed with the script store's private tokens.
* **Reuse**: the next run offers the matching entries (domain, not retired, trusted first) as a short list in the tool
  description; they run through the same checks.  Every entry is validated on load (schema, hash); a broken one is
  skipped and reported.
* **Export** (:func:`export_trusted`): trusted entries + an index for a human review; nothing is committed
  automatically.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import logging
import math
import operator
import re
import shutil
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

LOGGER = logging.getLogger(__name__)

SCHEMA_VERSION = 1
STATUS_CANDIDATE, STATUS_TRUSTED, STATUS_RETIRED = "candidate", "trusted", "retired"
STATUS_AUTO = "auto"  # A trusted script that runs before the AI (also without an LLM), see auto_rule
STATUSES = (STATUS_CANDIDATE, STATUS_TRUSTED, STATUS_RETIRED, STATUS_AUTO)
AUTO_MIN_PROJECTS = 3
AUTO_MIN_ACCEPTANCE = 0.8
AUTO_DEMOTE_ACCEPTANCE = 0.6
AUTO_RECENT_RUNS = 5  # the demotion looks at the acceptance of this many most recent runs
TRUSTED_AFTER = 2
RETIRE_AFTER = 2
OFFER_MAX = 8
MAX_PARAMS = 12
MAX_RUNS = 100
NAME_MAX = 40
EXPR_MAX = 80
DEFINE_TOOL = "define_object_type"
PLACE_TOOL = "place_object_type"
_SLUG = re.compile(r"[^a-z0-9_]+")
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
NUMERIC_KEYS = ("size", "at", "rotation_deg", "radius", "height", "z", "outline", "path", "section")


# ------------------------------------------------------------------------------------------------------ helpers
def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def library_dir(settings: Any = None) -> Path:
    configured = str(getattr(settings, "review_learned_dir", "") or "").strip()
    if configured:
        return Path(configured)
    from samcloud.assistant.scripts.store import knowledge_dir

    return Path(knowledge_dir()) / "learned_tools"


def slug(value: Any) -> str:
    text = _SLUG.sub("_", str(value or "").strip().lower()).strip("_")[:NAME_MAX]
    return text or "object_type"


def _scrub(text: Any) -> str:
    try:
        from samcloud.assistant.scripts.store import scrub_text

        return scrub_text(str(text or ""))
    except Exception:  # noqa: BLE001 - no private tokens known
        return str(text or "")


def evaluate(expression: Any, values: dict[str, float]) -> float:
    """A number or an arithmetic expression over the parameters (numbers, names, + - * /, unary minus, brackets)."""
    if isinstance(expression, bool):
        raise ValueError("a boolean is no number")
    if isinstance(expression, (int, float)):
        number = float(expression)
    else:
        text = str(expression or "").strip()
        if not text or len(text) > EXPR_MAX:
            raise ValueError(f"expression {text[:20]!r} is empty or too long")
        tree = ast.parse(text, mode="eval")

        def walk(node: ast.AST) -> float:
            if isinstance(node, ast.Expression):
                return walk(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value,
                                                                                                         bool):
                return float(node.value)
            if isinstance(node, ast.Name):
                if node.id not in values:
                    raise ValueError(f"unknown parameter {node.id!r}")
                return float(values[node.id])
            if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
                return _OPS[type(node.op)](walk(node.left), walk(node.right))
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                value = walk(node.operand)
                return -value if isinstance(node.op, ast.USub) else value
            raise ValueError(f"not allowed in an expression: {type(node).__name__}")

        number = walk(tree)
    if not math.isfinite(number):
        raise ValueError("the expression is not finite")
    return number


def _resolve(value: Any, values: dict[str, float]) -> Any:
    if isinstance(value, list):
        return [_resolve(item, values) for item in value]
    return evaluate(value, values)


# ------------------------------------------------------------------------------------------------------ the type
def normalise_type(raw: dict[str, Any], *, domain: str) -> dict[str, Any]:
    """A validated object type definition (raises ValueError with the reason)."""
    from samcloud.assistant.edits_custom import CATEGORIES, DEFAULT_IFC, IFC_CLASSES, MAX_PARTS, PART_TYPES

    if not isinstance(raw, dict):
        raise ValueError("an object type is an object")
    name = slug(raw.get("name"))
    category = str(raw.get("category") or "fixture")
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {', '.join(CATEGORIES)}")
    ifc_class = str(raw.get("ifc_class") or DEFAULT_IFC[category])
    if ifc_class not in IFC_CLASSES:
        raise ValueError(f"ifc_class must be one of {', '.join(IFC_CLASSES)}")
    params_raw = raw.get("params") or {}
    if not isinstance(params_raw, dict) or len(params_raw) > MAX_PARAMS:
        raise ValueError(f"params must be an object with at most {MAX_PARAMS} entries")
    params: dict[str, dict[str, float]] = {}
    for key, spec in params_raw.items():
        pname = slug(key)
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", pname) or not isinstance(spec, dict):
            raise ValueError(f"parameter {key!r} needs a name and {{min, max, default}}")
        low, high = float(spec.get("min")), float(spec.get("max"))
        default = float(spec.get("default", (low + high) / 2.0))
        if not (math.isfinite(low) and math.isfinite(high) and low <= default <= high):
            raise ValueError(f"parameter {pname}: min <= default <= max needed")
        params[pname] = {"min": low, "max": high, "default": default}
    recipe = raw.get("recipe")
    if not isinstance(recipe, list) or not recipe or len(recipe) > MAX_PARTS:
        raise ValueError(f"recipe must be a list of 1..{MAX_PARTS} primitives")
    clean_recipe = []
    for part in recipe:
        if not isinstance(part, dict) or part.get("type") not in PART_TYPES:
            raise ValueError(f"every recipe part needs a type in {', '.join(PART_TYPES)}")
        clean_recipe.append({key: copy.deepcopy(value) for key, value in part.items()
                             if key == "type" or key in NUMERIC_KEYS})
    tags = [slug(tag) for tag in (raw.get("tags") or [])][:6]
    mounting = str(raw.get("mounting") or "standing")
    definition = {"schema": SCHEMA_VERSION, "kind": "object_type", "name": name, "domain": domain,
                  "category": category, "ifc_class": ifc_class, "mounting": mounting, "tags": tags,
                  "purpose": _scrub(raw.get("purpose"))[:200], "params": params, "recipe": clean_recipe}
    definition.update({key: _scrub(raw[key]) for key in ("name_de", "name_en") if raw.get(key)})  # older types: none
    instantiate(definition, {})  # the defaults must build a valid element
    return definition


def type_hash(definition: dict[str, Any]) -> str:
    core = {key: definition.get(key) for key in ("domain", "category", "ifc_class", "mounting", "params", "recipe")}
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def instantiate(definition: dict[str, Any], values: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The ``parts`` of ``add_custom_element`` for parameter ``values`` (defaults for missing ones; bounds enforced).
    Raises ValueError for a value outside its bounds or a recipe that does not build."""
    from samcloud.assistant.edits import EditError
    from samcloud.assistant.edits_custom import compose

    resolved: dict[str, float] = {}
    given = dict(values or {})
    unknown = sorted(set(given) - set(definition["params"]))
    if unknown:
        raise ValueError(f"unknown parameter(s) {', '.join(unknown)}")
    for name, spec in definition["params"].items():
        value = float(given.get(name, spec["default"]))
        if not spec["min"] - 1e-9 <= value <= spec["max"] + 1e-9:
            raise ValueError(f"{name} = {value:g} is outside {spec['min']:g}..{spec['max']:g}")
        resolved[name] = value
    parts = []
    for part in definition["recipe"]:
        built = {"type": part["type"]}
        for key in NUMERIC_KEYS:
            if key in part:
                built[key] = _resolve(part[key], resolved)
        parts.append(built)
    try:
        compose({"parts": parts}, domain="outdoor" if definition.get("domain") == "outdoor" else "indoor")
    except EditError as error:
        raise ValueError(error.message) from None
    return parts


# ---------------------------------------------------------------------------------------------------- library
def _read(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


@dataclass
class LibraryEntry:
    id: str
    definition: dict[str, Any]
    manifest: dict[str, Any]

    @property
    def status(self) -> str:
        return str(self.manifest.get("status") or STATUS_CANDIDATE)

    def line(self) -> str:
        params = ", ".join(f"{name} {spec['min']:g}..{spec['max']:g}" for name, spec in self.definition["params"].items())
        return (f"{self.definition['name']} ({self.status}, {self.definition['category']}, "
                f"{len(self.definition['recipe'])} parts; {params or 'no parameters'})"
                + (f": {self.definition['purpose']}" if self.definition.get("purpose") else ""))


class Library:
    """The object-type library on disk (validated on load: broken entries are skipped and listed in ``skipped``)."""

    def __init__(self, root: Path, *, trusted_after: int = TRUSTED_AFTER, retire_after: int = RETIRE_AFTER) -> None:
        self.root = Path(root)
        self.trusted_after = max(1, int(trusted_after))
        self.retire_after = max(1, int(retire_after))
        self.skipped: list[dict[str, str]] = []

    @property
    def types_dir(self) -> Path:
        return self.root / "types"

    def entries(self, domain: str | None = None) -> list[LibraryEntry]:
        self.skipped = []
        found: list[LibraryEntry] = []
        if not self.types_dir.is_dir():
            return found
        for folder in sorted(self.types_dir.iterdir()):
            if not folder.is_dir():
                continue
            entry = self._load(folder)
            if entry is not None and (domain is None or entry.definition.get("domain") == domain):
                found.append(entry)
        return found

    def _load(self, folder: Path) -> LibraryEntry | None:
        definition, manifest = _read(folder / "entry.json"), _read(folder / "manifest.json")
        why = ""
        if definition is None or manifest is None:
            why = "entry.json / manifest.json missing or unreadable"
        else:
            try:
                normalised = normalise_type(definition, domain=str(definition.get("domain") or "indoor"))
                if type_hash(normalised) != manifest.get("hash") or type_hash(definition) != manifest.get("hash"):
                    why = "hash mismatch (the definition was changed outside SAMcloud)"
                elif manifest.get("status") not in STATUSES:
                    why = f"unknown status {manifest.get('status')!r}"
            except (ValueError, TypeError, KeyError) as error:
                why = f"invalid definition ({error})"[:200]
        if why:
            self.skipped.append({"entry": folder.name, "why": why})
            LOGGER.warning("learned tools: library entry %s skipped: %s", folder.name, why)
            return None
        return LibraryEntry(folder.name, definition, manifest)  # type: ignore[arg-type]

    def find(self, name_or_id: str, domain: str) -> LibraryEntry | None:
        key = str(name_or_id or "")
        rows = [entry for entry in self.entries(domain) if entry.status != STATUS_RETIRED
                and (entry.id == key or entry.definition["name"] == slug(key))]
        rows.sort(key=lambda entry: (entry.status != STATUS_TRUSTED, -int(entry.manifest.get("version") or 1)))
        return rows[0] if rows else None

    def offer(self, domain: str, limit: int = OFFER_MAX) -> list[LibraryEntry]:
        rows = [entry for entry in self.entries(domain) if entry.status != STATUS_RETIRED]
        rows.sort(key=lambda entry: (entry.status != STATUS_TRUSTED, -len(entry.manifest.get("runs") or []),
                                     entry.definition["name"]))
        latest: dict[str, LibraryEntry] = {}
        for entry in rows:
            latest.setdefault(entry.definition["name"], entry)
        return list(latest.values())[: max(0, int(limit))]

    def record(self, definition: dict[str, Any], run: dict[str, Any], *, origin: dict[str, Any],
               store_new: bool) -> tuple[LibraryEntry | None, str]:
        """Append one run of a type: an existing entry (same hash) gets the run and its status rule; a new proven type is
        stored as candidate (``store_new``).  Returns (entry, change) with change ``stored`` | ``promoted`` |
        ``retired`` | ``updated`` | ``not_stored``."""
        digest = type_hash(definition)
        existing = next((entry for entry in self.entries() if entry.manifest.get("hash") == digest), None)
        if existing is None:
            if not store_new:
                return None, "not_stored"
            versions = [entry for entry in self.entries(definition["domain"])
                        if entry.definition["name"] == definition["name"]]
            entry_id = f"{definition['domain']}-{definition['name']}-{digest[:10]}"
            manifest = {"id": entry_id, "hash": digest, "status": STATUS_CANDIDATE, "schema": SCHEMA_VERSION,
                        "version": 1 + max([int(entry.manifest.get("version") or 1) for entry in versions] or [0]),
                        "origin": {**origin, "date": now_iso()}, "runs": [run], "merged": []}
            folder = self.types_dir / entry_id
            _write(folder / "entry.json", definition)
            _write(folder / "manifest.json", manifest)
            return LibraryEntry(entry_id, definition, manifest), "stored"
        manifest = existing.manifest
        runs = (list(manifest.get("runs") or []) + [run])[-MAX_RUNS:]
        manifest["runs"] = runs
        if origin.get("model") and origin.get("model") not in (manifest.get("merged") or []) + [
                (manifest.get("origin") or {}).get("model")]:
            manifest["merged"] = list(manifest.get("merged") or []) + [origin.get("model")]
        change = "updated"
        proven_projects = {item.get("project") for item in runs if item.get("proven")}
        failed = sum(1 for item in runs if int(item.get("taken_back") or 0) > 0)
        if manifest.get("status") != STATUS_RETIRED and failed >= self.retire_after:
            manifest["status"], manifest["retired_at"], change = STATUS_RETIRED, now_iso(), "retired"
            manifest["retired_reason"] = f"elements taken back in {failed} runs"
        elif manifest.get("status") == STATUS_CANDIDATE and len(proven_projects) >= self.trusted_after:
            manifest["status"], manifest["trusted_at"], change = STATUS_TRUSTED, now_iso(), "promoted"
        _write(self.types_dir / existing.id / "manifest.json", manifest)
        return LibraryEntry(existing.id, existing.definition, manifest), change


    # ------------------------------------------------------------------------------------------- scripts
    @property
    def scripts_dir(self) -> Path:
        return self.root / "scripts"

    def script_entries(self, domain: str | None = None) -> list[LibraryEntry]:
        """The stored scripts (``scripts/<id>/entry.json`` + ``manifest.json``; hash checked, broken ones skipped)."""
        found: list[LibraryEntry] = []
        if not self.scripts_dir.is_dir():
            return found
        for folder in sorted(self.scripts_dir.iterdir()):
            if not folder.is_dir():
                continue
            definition, manifest = _read(folder / "entry.json"), _read(folder / "manifest.json")
            why = ""
            if definition is None or manifest is None:
                why = "entry.json / manifest.json missing or unreadable"
            elif script_hash(definition) != manifest.get("hash"):
                why = "hash mismatch (the script was changed outside SAMcloud)"
            elif manifest.get("status") not in STATUSES:
                why = f"unknown status {manifest.get('status')!r}"
            if why:
                self.skipped.append({"entry": f"scripts/{folder.name}", "why": why})
                continue
            if domain is None or definition.get("domain") == domain:
                found.append(LibraryEntry(folder.name, definition, manifest))  # type: ignore[arg-type]
        return found

    def record_script(self, definition: dict[str, Any], run: dict[str, Any], *, origin: dict[str, Any],
                      store_new: bool) -> tuple[LibraryEntry | None, str]:
        """One run of a script of the review.  A new script whose edits were accepted (``store_new``) is stored as
        ``candidate``; the same code (same hash = unchanged) proven on ``trusted_after`` distinct projects becomes
        ``trusted``; ``retire_after`` runs whose edits were all refused (or that crashed) retire it."""
        digest = script_hash(definition)
        existing = next((entry for entry in self.script_entries() if entry.manifest.get("hash") == digest), None)
        if existing is None:
            if not store_new:
                return None, "not_stored"
            entry_id = f"{definition['domain']}-{slug(definition['name'])}-{digest[:10]}"
            manifest = {"id": entry_id, "hash": digest, "status": STATUS_CANDIDATE, "schema": SCHEMA_VERSION,
                        "kind": "script", "version": 1, "origin": {**origin, "date": now_iso()}, "runs": [run],
                        "merged": []}
            manifest["trigger"] = derive_trigger(manifest)
            manifest["stats"] = success_stats(manifest)
            folder = self.scripts_dir / entry_id
            _write(folder / "entry.json", definition)
            _write(folder / "manifest.json", manifest)
            return LibraryEntry(entry_id, definition, manifest), "stored"
        manifest = existing.manifest
        runs = (list(manifest.get("runs") or []) + [run])[-MAX_RUNS:]
        manifest["runs"] = runs
        change = "updated"
        proven_projects = {item.get("project") for item in runs if item.get("proven")}
        failed = sum(1 for item in runs if item.get("failed"))
        if manifest.get("status") != STATUS_RETIRED and failed >= self.retire_after:
            manifest["status"], manifest["retired_at"], change = STATUS_RETIRED, now_iso(), "retired"
            manifest["retired_reason"] = f"edits refused or crashed in {failed} runs"
        elif manifest.get("status") == STATUS_CANDIDATE and len(proven_projects) >= self.trusted_after:
            manifest["status"], manifest["trusted_at"], change = STATUS_TRUSTED, now_iso(), "promoted"
        manifest["trigger"] = derive_trigger(manifest)
        auto_change = self.apply_auto_rule(manifest)
        if auto_change:
            change = auto_change
        self._sync_repo(existing.id, existing.definition, manifest)
        _write(self.scripts_dir / existing.id / "manifest.json", manifest)
        return LibraryEntry(existing.id, existing.definition, manifest), change

    # ---------------------------------------------------------------------------------------- auto stage
    auto_min_projects: int = AUTO_MIN_PROJECTS
    auto_min_acceptance: float = AUTO_MIN_ACCEPTANCE
    auto_demote_acceptance: float = AUTO_DEMOTE_ACCEPTANCE
    repo_root: Path | None = None  # samcloud/learned (set by configure_auto); None = no repository admission

    def configure_auto(self, settings: Any = None) -> "Library":
        """The auto promotion thresholds from the settings (``review_auto_min_projects`` / ``_min_acceptance`` /
        ``_demote_acceptance``)."""
        self.auto_min_projects = max(1, int(getattr(settings, "review_auto_min_projects", AUTO_MIN_PROJECTS)
                                            or AUTO_MIN_PROJECTS))
        self.auto_min_acceptance = float(getattr(settings, "review_auto_min_acceptance", AUTO_MIN_ACCEPTANCE)
                                         or AUTO_MIN_ACCEPTANCE)
        self.auto_demote_acceptance = float(getattr(settings, "review_auto_demote_acceptance",
                                                    AUTO_DEMOTE_ACCEPTANCE) or AUTO_DEMOTE_ACCEPTANCE)
        from samcloud.assistant.learned_repo import repo_root

        self.repo_root = repo_root(settings)
        return self

    def _sync_repo(self, entry_id: str, definition: dict[str, Any], manifest: dict[str, Any]) -> None:
        """The only writer of samcloud/learned: a measured-better trusted / auto entry is published there, a
        retired one gets the state retired in its meta.json (never from a script)."""
        if self.repo_root is None:
            return
        from samcloud.assistant import learned_repo

        try:
            if manifest.get("status") == STATUS_RETIRED:
                learned_repo.set_state(entry_id, str(definition.get("domain") or "indoor"), STATUS_RETIRED,
                                       str(manifest.get("retired_reason") or "retired"), root=self.repo_root)
            else:
                folder = learned_repo.publish(entry_id, definition, manifest, root=self.repo_root)
                if folder is not None:
                    manifest["repo"] = str(folder)
                elif manifest.get("repo"):  # admitted before, now a run made a value worse / failed: retired there
                    better, why = learned_repo.measured_better(manifest)
                    if not better:
                        learned_repo.set_state(entry_id, str(definition.get("domain") or "indoor"), STATUS_RETIRED,
                                               why, root=self.repo_root)
        except Exception as error:  # noqa: BLE001 - the local store stays the truth
            LOGGER.warning("learned tools: repository entry %s not updated (%s)", entry_id, type(error).__name__)

    def retire(self, entry: "LibraryEntry", reason: str) -> None:
        """Retire an entry after an error / a worse value in a project (local store and repository meta)."""
        manifest = entry.manifest
        manifest["status"], manifest["retired_at"], manifest["retired_reason"] = STATUS_RETIRED, now_iso(), reason
        folder = self.scripts_dir / entry.id
        if (folder / "manifest.json").is_file():
            _write(folder / "manifest.json", manifest)
        if self.repo_root is not None:
            from samcloud.assistant import learned_repo

            learned_repo.set_state(entry.id, str(entry.definition.get("domain") or "indoor"), STATUS_RETIRED, reason,
                                   root=self.repo_root)

    def apply_auto_rule(self, manifest: dict[str, Any]) -> str:
        """Promote a trusted script to ``auto`` or demote an auto script to ``trusted`` (see :func:`auto_rule`);
        returns ``"auto"`` | ``"demoted"`` | ``""`` and updates ``manifest`` in place."""
        verdict, why = auto_rule(manifest, min_projects=self.auto_min_projects,
                                 min_acceptance=self.auto_min_acceptance,
                                 demote_acceptance=self.auto_demote_acceptance)
        manifest["stats"] = success_stats(manifest)
        if verdict == "promote":
            manifest["status"], manifest["auto_at"], manifest["auto_reason"] = STATUS_AUTO, now_iso(), why
            return "auto"
        if verdict == "demote":
            manifest["status"], manifest["demoted_at"], manifest["demoted_reason"] = STATUS_TRUSTED, now_iso(), why
            return "demoted"
        return ""

    def update_auto(self) -> dict[str, list[str]]:
        """Run the auto rule over every stored script (e.g. after the settings changed); writes changed manifests."""
        changes: dict[str, list[str]] = {"auto": [], "demoted": []}
        for entry in self.script_entries():
            if entry.status == STATUS_RETIRED:
                continue
            change = self.apply_auto_rule(entry.manifest)
            if change:
                _write(self.scripts_dir / entry.id / "manifest.json", entry.manifest)
                changes[change].append(entry.id)
        return changes

    def record_auto_run(self, entry_id: str, run: dict[str, Any]) -> str:
        """One run of an auto script in the auto stage (accepted / rejected edits, score delta, hard veto,
        taken back); the auto rule is applied again (a bad run can demote it).  Returns the status change."""
        folder = self.scripts_dir / str(entry_id)
        manifest = _read(folder / "manifest.json")
        if manifest is None:
            return ""
        run = {**run, "auto": True, "at": run.get("at") or now_iso()}
        manifest["runs"] = (list(manifest.get("runs") or []) + [run])[-MAX_RUNS:]
        change = self.apply_auto_rule(manifest)
        definition = _read(folder / "entry.json") or {}
        self._sync_repo(str(entry_id), definition, manifest)
        _write(folder / "manifest.json", manifest)
        return change


def script_hash(definition: dict[str, Any]) -> str:
    core = {key: definition.get(key) for key in ("domain", "code")}
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def script_definition(script_id: str, domain: str, name: str = "") -> tuple[dict[str, Any] | None, str]:
    """The library definition of a script of the script store (code without comments, nothing private: the store's
    export rule), else (None, why)."""
    from samcloud.assistant.scripts import store

    meta = store.load_meta(str(script_id)) or {}
    code = store.load_code(str(script_id))
    if not code:
        return None, "script code missing"
    clean, why = store.exportable_code(code)
    if clean is None:
        return None, f"not stored: {why}"
    return {"schema": SCHEMA_VERSION, "kind": "script", "name": slug(meta.get("name") or name or script_id),
            "domain": domain, "purpose": _scrub(meta.get("purpose"))[:200], "code": clean,
            "params_schema": copy.deepcopy(meta.get("params_schema") or {}), "store_id": str(script_id)}, ""


def _acceptance(runs: list[dict[str, Any]]) -> float | None:
    accepted = sum(max(0, int(item.get("accepted") or 0)) for item in runs)
    rejected = sum(max(0, int(item.get("rejected") or 0)) for item in runs)
    return None if accepted + rejected == 0 else accepted / float(accepted + rejected)


def success_stats(manifest: dict[str, Any]) -> dict[str, Any]:
    """The success statistic of a script: per project accepted / rejected edits and the summed score delta,
    overall acceptance, proven projects, hard-veto runs and auto runs that were taken back."""
    runs = [item for item in manifest.get("runs") or [] if isinstance(item, dict)]
    projects: dict[str, dict[str, Any]] = {}
    for item in runs:
        row = projects.setdefault(str(item.get("project") or "?"), {"accepted": 0, "rejected": 0, "score_delta": 0.0,
                                                                    "runs": 0})
        row["accepted"] += max(0, int(item.get("accepted") or 0))
        row["rejected"] += max(0, int(item.get("rejected") or 0))
        row["runs"] += 1
        try:
            row["score_delta"] = round(row["score_delta"] + float(item.get("score_delta") or 0.0), 3)
        except (TypeError, ValueError):
            pass
    acceptance = _acceptance(runs)
    return {"projects": projects, "acceptance": None if acceptance is None else round(acceptance, 3),
            "proven_projects": len({item.get("project") for item in runs if item.get("proven")}),
            "hard_vetoes": sum(1 for item in runs if item.get("hard_veto")),
            "auto_runs": sum(1 for item in runs if item.get("auto")),
            "auto_taken_back": sum(1 for item in runs if item.get("auto") and item.get("taken_back"))}


def auto_rule(manifest: dict[str, Any], *, min_projects: int = AUTO_MIN_PROJECTS,
              min_acceptance: float = AUTO_MIN_ACCEPTANCE,
              demote_acceptance: float = AUTO_DEMOTE_ACCEPTANCE) -> tuple[str, str]:
    """(``"promote"`` | ``"demote"`` | ``""``, why).

    Promotion to ``auto``: status trusted, proven on >= ``min_projects`` distinct projects, acceptance of all its
    edits >= ``min_acceptance`` and no run with a hard-veto violation.  Demotion back to ``trusted``: an auto script
    with a hard-veto violation, two auto runs that were taken back (they made the score worse), or an acceptance of
    the last :data:`AUTO_RECENT_RUNS` runs below ``demote_acceptance``."""
    status = str(manifest.get("status") or STATUS_CANDIDATE)
    runs = [item for item in manifest.get("runs") or [] if isinstance(item, dict)]
    stats = success_stats(manifest)
    if status == STATUS_AUTO:
        recent = _acceptance(runs[-AUTO_RECENT_RUNS:])
        last_auto = [item for item in runs if item.get("auto")]
        if any(item.get("hard_veto") for item in last_auto[-AUTO_RECENT_RUNS:]):
            return "demote", "an auto run violated a hard veto"
        if sum(1 for item in last_auto[-AUTO_RECENT_RUNS:] if item.get("taken_back")) >= 2:
            return "demote", "two auto runs made the score worse and were taken back"
        if recent is not None and recent < float(demote_acceptance):
            return "demote", f"acceptance of the recent runs {recent:.0%} < {float(demote_acceptance):.0%}"
        return "", ""
    if status != STATUS_TRUSTED:
        return "", ""
    if stats["proven_projects"] < int(min_projects):
        return "", f"proven on {stats['proven_projects']} of {int(min_projects)} projects"
    if stats["hard_vetoes"]:
        return "", "a run violated a hard veto"
    if stats["acceptance"] is None or float(stats["acceptance"]) < float(min_acceptance):
        return "", f"acceptance {stats['acceptance']} < {float(min_acceptance):.0%}"
    return "promote", (f"trusted, proven on {stats['proven_projects']} projects, acceptance "
                       f"{float(stats['acceptance']):.0%}, no hard veto")


def derive_trigger(manifest: dict[str, Any]) -> dict[str, Any]:
    """The trigger condition of a script: an explicit ``trigger`` of the manifest stays; otherwise the checks
    that failed and the element types it edited in its proven runs (fires when one of the checks fails below
    ``below`` or, without checks, when one of the types is in the model)."""
    current = manifest.get("trigger") if isinstance(manifest.get("trigger"), dict) else {}
    if current.get("source") == "manual":
        return current
    checks: list[str] = []
    types: list[str] = []
    for item in manifest.get("runs") or []:
        if not isinstance(item, dict) or not item.get("proven"):
            continue
        for check in item.get("checks") or []:
            if str(check) not in checks:
                checks.append(str(check))
        for kind in item.get("types") or []:
            if str(kind) not in types:
                types.append(str(kind))
    return {"source": "derived", "checks": checks[:8], "types": types[:8], "below": float(current.get("below", 1.0))}


def trigger_matches(trigger: dict[str, Any] | None, failing: list[dict[str, Any]], types: Iterable[str]) -> tuple[bool, str]:
    """Whether the trigger fires: a listed check fails (score below ``below``) or, without checks, a listed element
    type is present; a trigger without checks and types always fires.  Returns (fires, why)."""
    trigger = dict(trigger or {})
    checks = [str(item) for item in trigger.get("checks") or []]
    kinds = [str(item) for item in trigger.get("types") or []]
    below = float(trigger.get("below", 1.0) or 1.0)
    if checks:
        hit = [row for row in failing or [] if str(row.get("id")) in checks and float(row.get("score") or 0.0) < below]
        if hit:
            return True, f"check {hit[0]['id']} fails ({float(hit[0].get('score') or 0.0):.2f})"
        return False, f"none of {', '.join(checks[:4])} fails"
    present = set(str(item) for item in types)
    if kinds:
        hit_types = [kind for kind in kinds if kind in present]
        return (True, f"element type {hit_types[0]} present") if hit_types else (False, "no element of its types")
    return True, "no trigger condition (always)"


ELEMENT_TYPES = ("building", "site_wall", "fence", "curb", "tree", "shrub", "manhole", "pavement", "terrain", "wall",
                 "door", "window", "opening", "furniture", "room", "stair", "column", "ceiling_object")


def types_from_ops(ops: Iterable[str]) -> list[str]:
    """The element types named by edit op names (``delete_fence`` -> fence, ``set_site_wall`` -> site_wall)."""
    found: list[str] = []
    for op in ops:
        text = str(op or "")
        for kind in sorted(ELEMENT_TYPES, key=len, reverse=True):
            if kind in text:
                if kind not in found:
                    found.append(kind)
                break
    return found[:8]


def export_trusted(destination: Path, settings: Any = None) -> list[Path]:
    """Copy the trusted entries (definition + manifest) and an ``index.json`` to ``destination`` for a human review
    before they become part of SAMcloud (never committed automatically)."""
    library = Library(library_dir(settings))
    destination = Path(destination)
    written: list[Path] = []
    index = []
    for entry in library.entries():
        if entry.status not in (STATUS_TRUSTED, STATUS_AUTO):
            continue
        target = destination / "types" / entry.id
        target.mkdir(parents=True, exist_ok=True)
        for name in ("entry.json", "manifest.json"):
            shutil.copyfile(library.types_dir / entry.id / name, target / name)
            written.append(target / name)
        index.append({"id": entry.id, "name": entry.definition["name"], "domain": entry.definition["domain"],
                      "category": entry.definition["category"], "runs": len(entry.manifest.get("runs") or []),
                      "hash": entry.manifest.get("hash")})
    for entry in library.script_entries():  # Trusted and auto scripts too
        if entry.status not in (STATUS_TRUSTED, STATUS_AUTO):
            continue
        target = destination / "scripts" / entry.id
        target.mkdir(parents=True, exist_ok=True)
        for name in ("entry.json", "manifest.json"):
            shutil.copyfile(library.scripts_dir / entry.id / name, target / name)
            written.append(target / name)
        index.append({"id": entry.id, "name": entry.definition.get("name"), "domain": entry.definition.get("domain"),
                      "kind": "script", "status": entry.status, "runs": len(entry.manifest.get("runs") or []),
                      "trigger": entry.manifest.get("trigger"), "hash": entry.manifest.get("hash")})
    if index:
        _write(destination / "index.json", {"exported_at": now_iso(), "entries": index,
                                            "note": "review before adding to SAMcloud; nothing is committed automatically"})
        written.append(destination / "index.json")
    return written


# --------------------------------------------------------------------------------------------------- per review
@dataclass
class _Use:
    definition: dict[str, Any]
    source: str  # created | library
    entry_id: str = ""
    placed: list[str] = field(default_factory=list)  # element ids created by place_object_type
    refused: int = 0


class LearnedTools:
    """The object types of one review: the tools, the usage and the end-of-run bookkeeping (see the module doc)."""

    def __init__(self, project: Any, scope: str, kind: str, settings: Any = None, *, project_hash: str = "",
                 model: str = "") -> None:
        self.project = project
        self.scope = scope
        self.kind = "outdoor" if str(kind) == "outdoor" else "indoor"
        self.enabled = bool(getattr(settings, "review_learned_tools", True))
        self.library = Library(library_dir(settings),
                               trusted_after=int(getattr(settings, "review_learned_trusted_after", TRUSTED_AFTER)),
                               retire_after=int(getattr(settings, "review_learned_retire_after", RETIRE_AFTER)))
        self.library.configure_auto(settings)
        self.failing_checks: list[str] = []  # The failing checks at the start (trigger of the scripts)
        self.script_ops: dict[str, list[str]] = {}  # Script id -> the ops of its edits (element types)
        self.offer_max = int(getattr(settings, "review_learned_offer_max", OFFER_MAX))
        self.project_hash = str(project_hash or "")[:64]
        self.model = str(model or "")[:80]
        self.uses: dict[str, _Use] = {}  # by type name
        self.started = time.monotonic()
        self.changes: dict[str, list[str]] = {"stored": [], "promoted": [], "retired": [], "not_stored": []}
        self._offered: list[LibraryEntry] = []

    # ----------------------------------------------------------------------------------------------- tools
    def tool_specs(self, lean: bool = False) -> list[dict[str, Any]]:
        """``[{"name", "description", "parameters"}]`` of the two tools (empty when switched off; ``lean``: short
        descriptions, at most 3 library entries)."""
        if not self.enabled:
            return []
        from samcloud.assistant.edits_custom import PART_SCHEMA, PROPERTIES

        self._offered = self.library.offer(self.kind, min(self.offer_max, 3) if lean else self.offer_max)
        offered = "; ".join(entry.line() for entry in self._offered)
        param = {"type": "object", "properties": {"min": {"type": "number"}, "max": {"type": "number"},
                                                  "default": {"type": "number"}}, "required": ["min", "max"]}
        part = copy.deepcopy(PART_SCHEMA)
        for key in NUMERIC_KEYS:  # numbers or expressions over the parameters
            if key in part["properties"]:
                part["properties"][key] = {"description": "number, expression over the parameters, or a list of them"}
        names = {key: copy.deepcopy(PROPERTIES[key]) for key in ("name_de", "name_en")}
        define = {"name": DEFINE_TOOL,
                  "description": ("Define your own object type (a parametric family) when no op / kind fits and the "
                                  "object repeats (stairs, shelves, dormers): parameters with bounds and a recipe of "
                                  "add_custom_element parts whose numbers may be expressions like 'w - 0.04'. Use it "
                                  "with place_object_type. name_de + name_en: its display name. Proven types are kept for the next runs."),
                  "parameters": {"type": "object", "properties": {
                      "name": {"type": "string", "description": "id of the type"}, **names, "category": copy.deepcopy(PROPERTIES["category"]),
                      "ifc_class": copy.deepcopy(PROPERTIES["ifc_class"]), "purpose": {"type": "string"},
                      "tags": {"type": "array", "items": {"type": "string"}},
                      "mounting": copy.deepcopy(PROPERTIES["mounting"]),
                      "params": {"type": "object", "additionalProperties": param},
                      "recipe": {"type": "array", "items": part, "minItems": 1}}, "required": ["name", "recipe"]}}
        place = {"name": PLACE_TOOL,
                 "description": ("Place an object type (yours or from the library) as a custom element: type name, "
                                 "parameter values, placement. Judged by photos AND depth maps like every edit."
                                 + (f" Library: {offered}." if offered else " The library is empty.")),
                 "parameters": {"type": "object", "properties": {
                     "type": {"type": "string"}, "values": {"type": "object"},
                     "placement": copy.deepcopy(PROPERTIES["placement"]), **names,
                     "reason": {"type": "string"},
                     "evidence": {"type": "string", "enum": ["photo", "points", "mixed"]}},
                     "required": ["type", "placement"]}}
        if lean:  # a small context window: only the proven library types (like the photo tools, the long schemas stay
            # out; the system measures the same way for every provider)
            if not offered:
                return []
            place["description"] = f"Place a library object type as a custom element. Library: {offered}."
            return [place]
        return [define, place]

    def define(self, arguments: dict[str, Any]) -> dict[str, Any]:
        from samcloud.assistant.edits import element_name_pair

        try:
            named = arguments.get("name_de") or arguments.get("name_en")  # the id alone does when the tables know it
            names = element_name_pair(arguments.get("name_de"), arguments.get("name_en"),
                                      None if named else str(arguments.get("name") or "").replace("_", " "))
            definition = normalise_type({**arguments, "name_de": names["de"], "name_en": names["en"]}, domain=self.kind)
        except (ValueError, TypeError, KeyError, SyntaxError) as error:
            return {"ok": False, "error": f"object type not valid: {error}"[:300]}
        self.uses[definition["name"]] = _Use(definition, "created")
        return {"ok": True, "type": definition["name"], "hash": type_hash(definition)[:10],
                "note": "place it with place_object_type (values within the bounds)"}

    def resolve(self, name: str) -> _Use | None:
        key = slug(name)
        if key in self.uses:
            return self.uses[key]
        entry = self.library.find(name, self.kind)
        if entry is None:
            return None
        use = _Use(copy.deepcopy(entry.definition), "library", entry.id)
        self.uses[entry.definition["name"]] = use
        return use

    def op_params(self, arguments: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        """The ``add_custom_element`` parameters of a ``place_object_type`` call, else (None, why)."""
        use = self.resolve(str(arguments.get("type") or ""))
        if use is None:
            return None, f"unknown object type {arguments.get('type')!r} (define it first or pick one of the library)"
        try:
            parts = instantiate(use.definition, arguments.get("values") if isinstance(arguments.get("values"), dict)
                                else {})
        except (ValueError, TypeError, ZeroDivisionError, SyntaxError) as error:
            use.refused += 1
            return None, f"{use.definition['name']}: {error}"[:300]
        def plain_name(text: Any) -> str:
            return " ".join(unicodedata.normalize("NFC", str(text)).split()).casefold()

        definition = use.definition
        named = {key: arguments[key] for key in ("name", "name_de", "name_en") if arguments.get(key)}
        own = {key: definition[key] for key in ("name_de", "name_en") if definition.get(key)}
        if {plain_name(text) for text in named.values()} <= {plain_name(text) for text in own.values()}:
            # no name, or only names of the type: its pair; a type stored without: its id, when the label tables know it
            named = own or {"name": definition["name"].replace("_", " ")}
        params = {**named, "category": definition["category"],
                  "ifc_class": definition["ifc_class"], "mounting": definition.get("mounting") or "standing",
                  "placement": copy.deepcopy(arguments.get("placement") or {}), "parts": parts,
                  "object_type": definition["name"]}
        return params, ""

    def note_placed(self, type_name: str, created: list[str]) -> None:
        use = self.uses.get(slug(type_name))
        if use is not None:
            use.placed.extend(str(item) for item in created)

    def handler(self, ctx: Any, call: Any) -> Any:
        """The ExtraTool handler of both tools (``place_object_type`` dispatches ``add_custom_element`` on the turn's
        proposal, so the QA gate of the turn and the score guard judge it)."""
        from samcloud.assistant.providers.base import ToolCall
        from samcloud.assistant.tools import ToolResult, dispatch

        arguments = call.arguments if isinstance(call.arguments, dict) else {}
        if call.name == DEFINE_TOOL:
            payload = self.define(arguments)
            return ToolResult(json.dumps(payload), [], not payload["ok"], None if payload["ok"] else
                              "assistant.agent.tool_failed")
        params, why = self.op_params(arguments)
        if params is None:
            return ToolResult(json.dumps({"ok": False, "error": why}), [], True, "assistant.agent.tool_failed")
        params["reason"] = str(arguments.get("reason") or f"object type {params['object_type']}")[:300]
        if arguments.get("evidence") in ("photo", "points", "mixed"):
            params["evidence"] = arguments["evidence"]
        if arguments.get("marking"):  # the user's marking of the chat question (samcloud.assistant.markings)
            params["marking"] = arguments["marking"]
        before = len(getattr(ctx.proposal, "ops", None) or [])
        result = dispatch(ctx, ToolCall(f"{call.id}-t", "add_custom_element", params))
        if not result.error:
            created = [str(item) for op in (ctx.proposal.ops or [])[before:]
                       for item in (op.params or {}).get("_created_ids") or []]
            self.note_placed(params["object_type"], created)
        else:
            use = self.uses.get(slug(params["object_type"]))
            if use is not None:
                use.refused += 1
        return result

    # ----------------------------------------------------------------------------------------------- end of run
    def _kept(self, model: Any, ids: list[str]) -> list[str]:
        present: set[str] = set()
        for item in getattr(model, "furniture", None) or []:
            present.add(str(getattr(item, "id", "")))
        elements = getattr(model, "elements", None)
        if isinstance(elements, dict):
            present |= {str(key) for key in elements}
        return [item for item in ids if item in present]

    def finish_scripts(self, usage: dict[str, Any] | None, names: dict[str, str] | None, delta: float | None,
                       seconds: float) -> list[dict[str, Any]]:
        """Every script of this run that led to an accepted edit is stored in the library as ``candidate`` (later
        runs of the same code count towards ``trusted`` / ``retired``); a script without accepted edits only updates
        an existing entry."""
        rows: list[dict[str, Any]] = []
        for script_id, counters in sorted((usage or {}).items()):
            counters = counters if isinstance(counters, dict) else {}

            def count(key: str, _counters: dict[str, Any] = counters) -> int:
                try:
                    return max(0, int(_counters.get(key) or 0))
                except (TypeError, ValueError):
                    return 0

            calls, accepted, rejected = count("calls"), count("accepted"), count("rejected")
            crashed = count("errors") + count("timeouts") > 0
            if calls == 0 and not crashed:
                continue
            proven = accepted >= 1 and not crashed and (delta is None or delta >= 0.0)
            run = {"project": self.project_hash, "domain": self.kind, "at": now_iso(), "calls": calls,
                   "accepted": accepted, "rejected": rejected, "crashed": crashed, "score_delta": delta,
                   "seconds": seconds, "proven": proven, "failed": crashed or (rejected > 0 and accepted == 0),
                   "checks": list(self.failing_checks)[:8],
                   "types": types_from_ops(self.script_ops.get(str(script_id)) or [])}
            name = str((names or {}).get(str(script_id)) or script_id)
            definition, why = script_definition(str(script_id), self.kind, name)
            if definition is None:
                self.changes.setdefault("not_stored", []).append(name)
                rows.append({"script": name, **run, "library": "not_stored", "why": why, "status": None})
                continue
            try:
                entry, change = self.library.record_script(definition, run, origin={"model": self.model,
                                                                                      "project": self.project_hash},
                                                           store_new=proven and self.enabled)
            except OSError as error:
                LOGGER.warning("learned tools: script not written to the library (%s)", error)
                entry, change = None, "not_stored"
            self.changes.setdefault(change, []).append(f"script:{definition['name']}")
            rows.append({"script": definition["name"], **run, "library": change,
                         "status": entry.status if entry is not None else None})
        return rows

    def finish(self, model: Any, *, score_before: Any = None, score_after: Any = None,
               photo_rows: list[dict[str, Any]] | None = None, script_counts: dict[str, Any] | None = None,
               script_usage: dict[str, Any] | None = None, script_names: dict[str, str] | None = None
               ) -> dict[str, Any]:
        """Prove / record every used type (and every script with accepted edits) and return the
        ``learned_tools`` block of the report."""
        seconds = round(time.monotonic() - self.started, 1)
        delta = None
        try:
            if score_before is not None and score_after is not None:
                delta = round(float(score_after) - float(score_before), 3)
        except (TypeError, ValueError):
            delta = None
        vetoed = {str(row.get("element")) for row in photo_rows or [] if row.get("result") == "vetoed"}
        created = used_library = 0
        rows = []
        for name, use in sorted(self.uses.items()):
            created += use.source == "created"
            used_library += use.source == "library" and bool(use.placed)
            if not use.placed:
                continue
            kept = self._kept(model, use.placed)
            taken_back = len(use.placed) - len(kept)
            proven = bool(kept) and taken_back == 0 and not (set(kept) & vetoed) and (delta is None or delta >= 0.0)
            run = {"project": self.project_hash, "domain": self.kind, "at": now_iso(), "placed": len(use.placed),
                   "kept": len(kept), "taken_back": taken_back, "refused": use.refused, "score_delta": delta,
                   "seconds": seconds, "proven": proven}
            try:
                entry, change = self.library.record(use.definition, run, origin={"model": self.model,
                                                                                   "project": self.project_hash},
                                                    store_new=proven and self.enabled)
            except OSError as error:
                LOGGER.warning("learned tools: library not written (%s)", error)
                entry, change = None, "not_stored"
            self.changes.setdefault(change, []).append(name)
            rows.append({"type": name, "source": use.source, **run, "library": change,
                         "status": entry.status if entry is not None else None})
        script_rows = self.finish_scripts(script_usage, script_names, delta, seconds)
        counts = dict(script_counts or {})
        return {"created": created + int(counts.get("created") or 0),
                "used_from_library": used_library + int(counts.get("used_from_library") or 0),
                "promoted": len(self.changes.get("promoted") or []) + int(counts.get("promoted") or 0),
                "retired": len(self.changes.get("retired") or []) + int(counts.get("retired") or 0),
                "stored": len(self.changes.get("stored") or []), "types": rows, "scripts": counts,
                "script_entries": script_rows,
                "library_skipped": list(self.library.skipped), "library": str(self.library.root)}


__all__ = ["DEFINE_TOOL", "PLACE_TOOL", "STATUS_AUTO", "auto_rule", "derive_trigger", "success_stats",
           "trigger_matches", "types_from_ops", "Library", "LibraryEntry", "LearnedTools", "evaluate", "export_trusted",
           "instantiate", "library_dir", "normalise_type", "script_definition", "script_hash", "type_hash"]
