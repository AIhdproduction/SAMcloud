# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Export of what this installation learned into the repository, so everybody who downloads SAMcloud benefits.

:func:`export_to_repo` (the button "In Repo übernehmen / Export to repo" in the settings) writes

* the general lessons to ``samcloud/assistant/knowledge_base/<kind>.jsonl`` and
* the adopted helper scripts through :func:`samcloud.assistant.scripts.export_adopted_to_repo`.

What is exported is scrubbed a second time and strictly (:mod:`samcloud.assistant.knowledge.scrub`): no project names,
paths, user or computer names, no coordinates; element ids only inside examples; the user's own sentences (``wish``)
never leave the machine (neither does a template rule that only quotes them).  Only lessons that are active and did
not hurt (``hurt <= helped``) are exported.  :func:`export_preview` says beforehand what would be written.  The export
only writes files: it never runs git (no add, commit or push); the user checks and commits the written files.  A lesson
that says the same as a shipped one is merged into it (counters added), not written twice.  Files are only ever
written or extended, never removed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from samcloud.assistant.knowledge import paths
from samcloud.assistant.knowledge.scrub import is_generic, scrub_example, scrub_text
from samcloud.assistant.knowledge.store import (
    MAX_EXAMPLES,
    STATUS_ACTIVE,
    TEMPLATE_HEAD,
    Lesson,
    _read_file,
    is_similar,
    lesson_id,
    load_local,
    now_iso,
    write_lessons,
)

LOGGER = logging.getLogger(__name__)


def exportable(lesson: Lesson) -> bool:
    """A local lesson good enough for everybody: active, never hurt more than it helped, and a real rule (a template
    rule that only quotes the user's chat sentence stays local: the user's own words never leave the machine)."""
    return (lesson.status == STATUS_ACTIVE and lesson.hurt <= lesson.helped and bool(lesson.text.strip())
            and TEMPLATE_HEAD not in lesson.text)


def scrubbed(lesson: Lesson, forbidden: list[str] | None = None) -> Lesson | None:
    """The export form of a lesson (source ``"repo"``, no wish, strictly scrubbed text and examples); None when
    nothing generic is left."""
    text = scrub_text(lesson.text, forbidden=forbidden or ())
    if not is_generic(text):
        return None
    examples = [scrub_example(item, forbidden=forbidden or (), strict=True) for item in lesson.examples]
    return Lesson(id=lesson_id(lesson.kind, text), kind=lesson.kind, text=text, source="repo",
                  created=(lesson.created or now_iso())[:10], seen=lesson.seen, helped=lesson.helped, hurt=lesson.hurt,
                  score_delta_sum=round(lesson.score_delta_sum, 2), examples=[item for item in examples if item][:MAX_EXAMPLES])


def _project_names() -> list[str]:
    """Names of the project folders of this installation (never exported): the ``projects`` folder of the repository."""
    names: list[str] = []
    try:
        root = Path(__file__).resolve().parents[3] / "projects"
        if root.is_dir():
            names = [entry.name for entry in root.iterdir() if entry.is_dir() and len(entry.name) >= 4
                     and not entry.name.startswith(("_", "."))]
    except OSError:
        names = []
    return names


def _add_counters(known: Lesson, extra: Lesson) -> bool:
    """Add the counters and new examples of ``extra`` to ``known``; False when there was nothing to add."""
    changed = bool(extra.seen or extra.helped or extra.hurt or extra.score_delta_sum)
    known.seen += extra.seen
    known.helped += extra.helped
    known.hurt += extra.hurt
    known.score_delta_sum = round(known.score_delta_sum + extra.score_delta_sum, 2)
    for item in extra.examples:
        if item not in known.examples and len(known.examples) < MAX_EXAMPLES:
            known.examples = [*known.examples, item]
            changed = True
    return changed


def _plan_lessons(kind: str) -> dict[str, Any]:
    """What an export of ``kind`` would do, without writing: ``{"target", "real", "shipped", "records", "bound",
    "added", "merged", "local_only", "new_texts"}`` (call under the store lock)."""
    kind = paths.normalize_kind(kind)
    target = paths.baseline_path(kind, export=True)
    real = target == paths.baseline_path(kind)
    shipped = _read_file(target, "repo") if (real or target.is_file()) else _read_file(paths.baseline_path(kind), "repo")
    by_id = {lesson.id: lesson for lesson in shipped}
    forbidden = _project_names()
    records = load_local(kind)
    added = merged = local_only = 0
    new_texts: list[str] = []
    bound: dict[int, Lesson] = {}  # index of the local record -> its shipped lesson
    for index, local in enumerate(records):
        if not exportable(local):
            local_only += 1 if local.status != "deleted" else 0
            continue
        if local.id in by_id:  # the local counters of a shipped lesson
            if _add_counters(by_id[local.id], Lesson(id=local.id, kind=kind, text="", source="repo", seen=local.seen,
                                                     helped=local.helped, hurt=local.hurt,
                                                     score_delta_sum=local.score_delta_sum)):
                merged += 1
                bound[index] = by_id[local.id]
            continue
        clean = scrubbed(local, forbidden)
        if clean is None:
            local_only += 1
            continue
        known = by_id.get(clean.id) or next((lesson for lesson in shipped if is_similar(lesson.text, clean.text)), None)
        if known is not None:
            if _add_counters(known, clean):
                merged += 1
            bound[index] = known
            continue
        shipped.append(clean)
        by_id[clean.id] = clean
        bound[index] = clean
        added += 1
        new_texts.append(clean.text)
    return {"target": target, "real": real, "shipped": shipped, "records": records, "bound": bound, "added": added,
            "merged": merged, "local_only": local_only, "new_texts": new_texts}


def export_lessons(kind: str) -> tuple[Path | None, int, int]:
    """Merge the exportable local lessons of ``kind`` into the shipped file.  Returns (path written or None, lessons
    added, lessons merged into an existing one).

    After a real export (into the baseline this installation reads) every exported local record becomes the local
    shadow of its shipped lesson with zero counters, so the next export adds nothing twice."""
    from samcloud.assistant.knowledge.store import _LOCK, _save_local

    kind = paths.normalize_kind(kind)
    with _LOCK:
        plan = _plan_lessons(kind)
        added, merged, target, records = plan["added"], plan["merged"], plan["target"], plan["records"]
        if not added and not merged:
            return None, 0, 0
        shipped = plan["shipped"]
        for lesson in shipped:
            lesson.source, lesson.status, lesson.wish, lesson.updated = "repo", STATUS_ACTIVE, "", ""
        write_lessons(target, shipped)
        if plan["real"]:
            for index, lesson in plan["bound"].items():
                record = records[index]
                record.id, record.text = lesson.id, lesson.text
                record.seen = record.helped = record.hurt = 0
                record.score_delta_sum = 0.0
            _save_local(kind, records)
    return target, added, merged


def _script_preview() -> dict[str, Any]:
    """What the script export would write, without writing: ``{"new", "changed", "unchanged", "blocked", "dir"}``
    (names ``kind/name``; ``blocked`` = ``[{"name", "reason"}]``: adopted scripts that carry a path, a private name or an
    absolute coordinate and therefore stay local)."""
    result: dict[str, Any] = {"new": [], "changed": [], "unchanged": [], "blocked": [], "dir": ""}
    try:
        from samcloud.assistant.scripts import store as script_store
        from samcloud.assistant.scripts.checker import check_code
    except Exception:  # noqa: BLE001 - the script package is optional
        return result
    root = script_store.export_library_dir()
    result["dir"] = str(root)
    tokens = script_store._private_tokens()
    for kind in paths.KINDS:
        for meta in script_store.adopted_scripts(kind):
            name = script_store.sanitize_name(meta.get("name"))
            code = script_store.load_code(str(meta.get("id")))
            if not code:
                continue
            clean, reason = script_store.exportable_code(code, tokens)
            check = check_code(clean) if clean is not None else None
            if clean is None or check is None or not check.ok:
                result["blocked"].append({"name": f"{kind}/{name}", "reason": reason or "static check"})
                continue
            shipped = script_store._read_json(root / kind / name / "meta.json") or {}
            if not shipped:
                result["new"].append(f"{kind}/{name}")
            elif str(shipped.get("hash") or "") != str(check.code_hash):
                result["changed"].append(f"{kind}/{name}")
            else:
                result["unchanged"].append(f"{kind}/{name}")
    return result


def export_preview(kind: str | None = None) -> dict[str, Any]:
    """What "Export to repo" would write, without writing anything (shown before the export):
    ``{"lessons_new", "lessons_merged", "lessons_local", "new_texts", "wishes_local", "scripts", "targets", "errors"}``.

    ``lessons_local`` counts the local lessons that are not exported (disabled, hurting, the user's template wishes,
    nothing generic left after scrubbing); ``wishes_local`` the user's own chat sentences, which never leave the
    machine.  Never raises."""
    from samcloud.assistant.knowledge.store import _LOCK

    preview: dict[str, Any] = {"lessons_new": 0, "lessons_merged": 0, "lessons_local": 0, "new_texts": [],
                               "wishes_local": 0, "scripts": {"new": [], "changed": [], "unchanged": [], "blocked": [],
                                                              "dir": ""},
                               "targets": [], "errors": []}
    for name in ([paths.normalize_kind(kind)] if kind else list(paths.KINDS)):
        try:
            with _LOCK:
                plan = _plan_lessons(name)
            preview["wishes_local"] += sum(1 for lesson in plan["records"] if lesson.wish and lesson.status != "deleted")
        except Exception as error:  # noqa: BLE001
            LOGGER.warning("assistant knowledge: export preview of %s failed (%s)", name, type(error).__name__)
            preview["errors"].append(f"{name}: {type(error).__name__}")
            continue
        preview["lessons_new"] += plan["added"]
        preview["lessons_merged"] += plan["merged"]
        preview["lessons_local"] += plan["local_only"]
        preview["new_texts"].extend(plan["new_texts"])
        preview["targets"].append(str(plan["target"]))
    try:
        preview["scripts"] = _script_preview()
        if preview["scripts"]["dir"]:
            preview["targets"].append(preview["scripts"]["dir"])
    except Exception as error:  # noqa: BLE001
        LOGGER.warning("assistant knowledge: script export preview failed (%s)", type(error).__name__)
        preview["errors"].append(f"scripts: {type(error).__name__}")
    return preview


def export_report(kind: str | None = None) -> dict[str, Any]:
    """Run the export and say what happened: ``{"paths", "lessons_added", "lessons_merged", "scripts", "errors"}``."""
    report: dict[str, Any] = {"paths": [], "lessons_added": 0, "lessons_merged": 0, "scripts": 0, "errors": []}
    for name in ([paths.normalize_kind(kind)] if kind else list(paths.KINDS)):
        try:
            path, added, merged = export_lessons(name)
        except Exception as error:  # noqa: BLE001 - one kind failing does not stop the other
            LOGGER.warning("assistant knowledge: export of %s lessons failed (%s)", name, type(error).__name__)
            report["errors"].append(f"{name}: {type(error).__name__}")
            continue
        if path is not None:
            report["paths"].append(path)
            report["lessons_added"] += added
            report["lessons_merged"] += merged
    try:
        from samcloud.assistant.scripts import export_adopted_to_repo
    except Exception:  # noqa: BLE001 - the script package is optional
        export_adopted_to_repo = None  # type: ignore[assignment]
    if export_adopted_to_repo is not None:
        try:
            written = [Path(item) for item in (export_adopted_to_repo() or [])]
            report["paths"].extend(written)
            report["scripts"] = len(written)
        except Exception as error:  # noqa: BLE001 - lessons are exported even when the scripts fail
            LOGGER.warning("assistant knowledge: script export failed (%s)", type(error).__name__)
            report["errors"].append(f"scripts: {type(error).__name__}")
    return report


def export_to_repo(kind: str | None = None) -> list[Path]:
    """Scrub and write the general lessons (of ``kind`` or of both kinds) into the repository baseline files and export
    the adopted scripts (:func:`samcloud.assistant.scripts.export_adopted_to_repo`).  Returns the files written."""
    return list(export_report(kind)["paths"])


__all__ = ["export_lessons", "export_preview", "export_report", "export_to_repo", "exportable", "scrubbed"]
