# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Storeys that a better detection no longer finds: their files go aside, the finished storeys stay finished.

A new detection does this itself (:func:`samcloud.dxf.jobs.run_levels`), but computes every storey again.  For a finished
project whose other storeys are right this command only drops the wrong storeys, renames the others and writes DXF, IFC, building
model and protocol again from the finished plans with their accepted AI edits.  No orthophoto, no plan, no AI review, no GPU::

    python -m samcloud.dxf.storey_files --project <project directory> [--dry-run]
    python -m samcloud.dxf.storey_files --project <project directory> --undo <folder the first call printed>

Files open in another program are found before anything is changed.  A call that was stopped in the middle is put back by the
next one, or by the next DXF/IFC job (:func:`repair_storeys`).

Nothing is deleted: everything goes to ``products/outdated_storeys/<time>``, with a copy of what is written again.  A new
detection also leaves the storeys it replaced there (``storeys.json``: names, heights and selection of the user)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from samcloud.dxf.state import LEVELS_DETECTED, LEVELS_USER, DxfProjectState, load_state, save_state
from samcloud.dxf.writer import sanitize_dxf_name

LOGGER = logging.getLogger("samcloud.dxf.jobs")
JOURNAL = "journal.json"
STOREYS = "storeys.json"
PRODUCTS = ("dxf", "bim", "ortho")
REPORT_LISTS = ("levels", "ai_review", "failed_levels", "levels_updated", "ai_review_incomplete")


def keep_storey_ids(before: list[dict[str, Any]], found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``found`` with the ids of ``before`` where it is the same storey: the one at the same place, however many there are.

    Plans, orthophotos and AI edits are filed under the id and measured from floor and ceiling: a storey keeps them when one
    below it disappears or appears.  One with the same floor and ceiling also keeps its heights and selection; the names are
    those of the new detection.  A storey that was not there gets an id no kept one has."""
    from samcloud.dxf.jobs import LEVEL_RENUMBERED_M, _same_height

    distances = sorted((abs(float(old["floor_z"]) - float(level["floor_z"])), place, index)
                       for place, level in enumerate(found) for index, old in enumerate(before))
    same: dict[int, int] = {}
    for distance, place, index in distances:
        if distance <= LEVEL_RENUMBERED_M and place not in same and index not in same.values():
            same[place] = index
    taken, known = {str(before[index]["id"]) for index in same.values()}, {str(level["id"]) for level in before}
    result: list[dict[str, Any]] = []
    for place, level in enumerate(found):
        old = before[same[place]] if place in same else None
        if old is None:
            free = (f"level_{number}" for number in range(1, 10_000) if f"level_{number}" not in known | taken)
            level = {**level, "id": level["id"] if str(level["id"]) not in taken else next(free)}
            taken.add(str(level["id"]))
        elif all(_same_height(old.get(key), level.get(key)) for key in ("floor_z", "ceiling_z")):
            level = {**level, **old, "name": level["name"]}
        else:
            level = {**level, "id": old["id"]}
        result.append(level)
    return result


def _changes(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """(ids that are gone or name another storey, names their exports and those of renamed storeys have)."""
    from samcloud.assistant.storeys import changed_storeys

    gone, names = set(changed_storeys(before, after)), {str(level["id"]): level.get("name") for level in after}
    return gone, {str(level.get("name")) for level in before if str(level["id"]) in gone or names[str(level["id"])] != level.get("name")}


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, text: str) -> None:
    from samcloud.dxf.jobs import replace_with_retry

    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(text.encode("utf-8"))
    replace_with_retry(temporary, path)


def _exports(project: Path, names: set[str]) -> list[Path]:
    wanted = {f"{sanitize_dxf_name(project.name)}_{sanitize_dxf_name(name)}{part}.dxf" for name in names for part in ("", "_3d", "_clean")}
    return [path for path in sorted((project / "products" / "dxf" / "export").glob("*.dxf*")) if path.name.split(".dxf")[0] + ".dxf" in wanted]


def _report_files(project: Path, level: str) -> list[Path]:
    """What the AI steps reported on one storey: ``reports/ai_<kind>_<id>.json``, ``photo_agreement_<id>.json`` and ``reports/ai_<kind>/<id>``."""
    reports = project / "reports"
    return [*sorted(reports.glob(f"ai_*_{level}.json")), *reports.glob(f"photo_agreement_{level}.json"), *(path for path in sorted(reports.glob(f"ai_*/{level}*")) if path.name.split(".")[0] == level)]


def _new_folder(project: Path) -> Path:
    folder = project / "products" / "outdated_storeys" / time.strftime("%Y%m%d_%H%M%S")
    names = [folder, *(folder.with_name(f"{folder.name}_{number}") for number in range(2, 1000))]
    return next(path for path in names if not path.exists())  # two detections within one second


def latest_folder(project: Path | str) -> str | None:
    """The newest folder of storeys put aside, relative to the project; the page tells the user when there is a new one."""
    folders = [path for path in (Path(project) / "products" / "outdated_storeys").glob("*") if path.is_dir()]
    return max(folders, key=lambda path: path.stat().st_ctime_ns).relative_to(project).as_posix() if folders else None


class NotPossible(RuntimeError):
    """The command cannot help this project; nothing was changed."""


class FilesInUse(NotPossible):
    """Files to move are open in another program; nothing was changed."""

    def __init__(self, project: Path, files: list[Path]) -> None:
        from samcloud.app.i18n import t

        names = [path.relative_to(project).as_posix() for path in files]
        super().__init__(t("dxf.compute.files_in_use", files=", ".join(names[:3]) + (f" (+{len(names) - 3})" if len(names) > 3 else "")))


def _blocked(path: Path, *, inside: bool = False) -> bool:
    """Whether Windows refuses to move ``path``: it is open, or for a folder ``inside`` a moved one, it is in use at all."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    name, folder = os.path.abspath(path), path.is_dir()
    name = name if len(name) < 240 or name.startswith("\\\\") else "\\\\?\\" + name
    delete, share_all, open_existing, backup_semantics = 0x00010000, 7, 3, 0x02000000
    handle = kernel32.CreateFileW(name, delete, share_all if folder and not inside else 0, None, open_existing, backup_semantics if folder else 0, None)
    if handle == wintypes.HANDLE(-1).value:
        return ctypes.get_last_error() not in (2, 3)  # gone since: nothing to move
    kernel32.CloseHandle(handle)
    return False


def files_in_use(paths: Iterable[Path]) -> list[Path]:
    """The files and folders of ``paths`` (with all they contain) that cannot be moved or replaced now.  A short look of the
    app or a virus scanner is waited for.  Only Windows refuses to move open files."""
    if sys.platform != "win32":
        return []
    items = {path: False for path in paths if path.exists()}
    for path in list(items):
        if path.is_dir():
            items.update({child: True for child in path.rglob("*")})
    for attempt in range(6):
        items = {path: inside for path, inside in items.items() if _blocked(path, inside=inside)}
        if not items:
            break
        time.sleep(0.25 if attempt < 5 else 0.0)
    return sorted(items)


def refuse_files_in_use(project: Path, paths: Iterable[Path]) -> None:
    if blocked := files_in_use(paths):
        raise FilesInUse(project, blocked)


def _started() -> dict[str, Any]:
    """What a journal holds until :func:`_finish`: which process works on it."""
    return {"finished": False, "pid": os.getpid(), "started": datetime.now(timezone.utc).isoformat()}


def _finish(journal: Path) -> None:
    _write(journal, json.dumps({**_read(journal), "finished": datetime.now(timezone.utc).isoformat()}, indent=2, ensure_ascii=False))


def _unfinished(project: Path) -> list[Path]:
    """Journals of a change of storeys that was stopped in the middle; :class:`NotPossible` while one is still at work."""
    from samcloud.core.processes import pid_reused
    from samcloud.dxf.job_runner import is_process_alive

    found = []
    for journal in sorted(path for name in (JOURNAL, STOREYS) for path in (project / "products" / "outdated_storeys").glob(f"*/{name}")):
        data = _read(journal)
        if data.get("finished") is not False:
            continue
        pid = data.get("pid")
        if isinstance(pid, int) and pid != os.getpid() and is_process_alive(pid) and not pid_reused(pid, data.get("started")):
            raise NotPossible(f"the storeys are being changed by another process ({pid})")
        found.append(journal)
    return found


def repair_storeys(project: Path | str) -> list[str]:
    """Bring a change of storeys that was stopped in the middle (crash, power cut, a file that was open) to an end, before
    anything is calculated again: the command is undone, the files a new detection had left over are moved.  Returns the folders."""
    from samcloud.scan_cad.project import is_scan_project

    project = Path(project).resolve()
    repaired = []
    for journal in _unfinished(project):
        LOGGER.warning(f"A change of the storeys was not finished ({journal.parent}); it is brought to an end first.")
        if journal.name == JOURNAL:
            undo(project, journal.parent, running=True)
        else:
            data, places = _read(journal), lambda levels: [(level["id"], level.get("name"), level["floor_z"]) for level in levels]
            before, after = data["levels"], data["after"]
            if not is_scan_project(project) and places(load_state(project).levels) != places(before):  # else it stopped before they were stored
                refuse_files_in_use(project, _affected(project, before, after))
                set_storeys_aside(project, before, after, journal.parent)
            _finish(journal)
        repaired.append(str(journal.parent))
    return repaired


def keep_replaced_storeys(project: Path | str, before: list[dict[str, Any]], levels_meta: dict[str, Any] | None, after: list[dict[str, Any]]) -> Path | None:
    """Write down the storeys a new detection replaces, before it does: every time, unlike ``state.previous_levels``, which
    holds only the last ones.  Returns the folder; None when the same detected storeys are found again.

    Raises :class:`FilesInUse` when a file to put aside is open in another program: the stored storeys then stay as they are."""
    gone, names = _changes(before, after)
    if not before or not (gone or names or (levels_meta or {}).get("source") != LEVELS_DETECTED):
        return None
    project = Path(project)
    refuse_files_in_use(project, _affected(project, before, after))
    folder = _new_folder(project)
    folder.mkdir(parents=True)
    _write(folder / STOREYS, json.dumps({"levels": before, "levels_meta": levels_meta, "after": after, **_started()}, indent=2, ensure_ascii=False))
    return folder


def finish_replaced_storeys(folder: Path) -> None:
    """All files of the storeys written down in ``folder`` are aside; without this :func:`repair_storeys` moves the rest."""
    _finish(folder / STOREYS)


def _moves(project: Path, before: list[dict[str, Any]], after: list[dict[str, Any]]) -> tuple[list[Path], list[Path]]:
    """(files and folders of the storeys that are gone, exports under a name that is gone)."""
    gone, names = _changes(before, after)
    return [path for level in sorted(gone) for path in (*(project / "products" / kind / level for kind in PRODUCTS), *_report_files(project, level))
            if path.exists()], _exports(project, names)


def _affected(project: Path, before: list[dict[str, Any]], after: list[dict[str, Any]]) -> list[Path]:
    """Everything a new detection moves or writes again."""
    moves, exports = _moves(project, before, after)
    if not moves and not exports:
        return []
    records = [project / "reports" / name for name in ("ai_review_stamp.json", "auto_dxf.json", "dxf_run_metrics.json")]
    return [*moves, *exports, *(project / "products" / "assistant" / level for level in _changes(before, after)[0]), *records,
            project / "products" / "dxf" / "export" / "last_export.json", project / "products" / "dxf" / "state.json"]


def set_storeys_aside(project: Path | str, before: list[dict[str, Any]], after: list[dict[str, Any]], target: Path | None = None) -> Path | None:
    """Move the files of the storeys of ``before`` that are gone in ``after`` to ``products/outdated_storeys/<time>`` and take
    them out of the reports (which are copied to ``records`` there first); exports under the old name of a renamed storey go too.
    Returns the folder, None without any file.  A file that cannot be moved does not stop the others; OSError names them.

    The edits, requests and chat of such a storey are moved by :func:`samcloud.assistant.storeys.save_storeys`."""
    from samcloud.dxf.jobs import replace_with_retry

    project = Path(project)
    moves, exports = _moves(project, before, after)
    target = target or _new_folder(project)
    failed = []
    for path in [*moves, *exports]:
        place = target / path.relative_to(project)
        place.parent.mkdir(parents=True, exist_ok=True)
        if place.exists():
            place = place.with_name(f"{time.time_ns()}_{place.name}")
        try:
            replace_with_retry(path, place)
        except OSError as error:
            failed.append(f"{path.relative_to(project).as_posix()} ({error.strerror or error})")
    _clean_records(project, _changes(before, after)[0], {path.name for path in exports}, target / "records")
    if failed:
        raise OSError(", ".join(failed))
    return target if moves or exports else None


def _clean_records(project: Path, gone: set[str], files: set[str], copies: Path) -> None:
    """Take storeys and exported files out of the records that cover several of them; ``copies`` gets the records as they were."""
    def rewrite(path: Path, data: dict[str, Any]) -> None:
        copies.mkdir(parents=True, exist_ok=True)
        if not (copies / path.name).exists():
            shutil.copy2(path, copies / path.name)
        _write(path, json.dumps(data, indent=2))

    def of_gone(item: Any) -> bool:
        return str(item.get("level") if isinstance(item, dict) else item) in gone

    manifest_path = project / "products" / "dxf" / "export" / "last_export.json"
    manifest = _read(manifest_path)
    if manifest:
        cleaned = {**manifest, "files": [name for name in manifest.get("files") or [] if Path(str(name)).name not in files]}
        if "file_languages" in manifest:
            cleaned["file_languages"] = {name: value for name, value in manifest["file_languages"].items() if name not in files}
        for key in ("assistant", "plan_sync"):
            if key in manifest:
                cleaned[key] = [item for item in manifest[key] if not of_gone(item)]
        if cleaned != manifest:
            rewrite(manifest_path, cleaned)

    reports = project / "reports"
    stamps = _read(reports / "ai_review_stamp.json")
    if gone & set(stamps):
        rewrite(reports / "ai_review_stamp.json", {key: value for key, value in stamps.items() if key not in gone})
    for name in ("auto_dxf.json", "dxf_run_metrics.json"):
        data = _read(reports / name)
        if not data:
            continue
        cleaned = {key: [item for item in value if not of_gone(item)] if key in REPORT_LISTS and isinstance(value, list) else value for key, value in data.items()}
        if of_gone(data):  # the last run was the one of the storey that is gone
            cleaned.pop("ai_review", None)
            cleaned["level"] = None
        if "ai_review_lines" in data:
            cleaned["ai_review_lines"] = [str(item["line"]) for item in cleaned.get("ai_review") or [] if isinstance(item, dict) and item.get("line")]
        if cleaned != data:
            rewrite(reports / name, cleaned)
            if "ai_review_lines" in data:
                from samcloud.dxf.ai_review import record_in_run_summary

                record_in_run_summary(project, cleaned["ai_review_lines"])


# ------------------------------------------------------------------------------------------------------------ finished projects


class UndoIncomplete(RuntimeError):
    """Some files could not be put back; everything else was, and the backup is complete."""


def _busy(project: Path) -> str | None:
    from samcloud.dxf.job_runner import DxfJobRunner

    if DxfJobRunner(project).is_running():
        return "a DXF/IFC job is running"
    progress = _read(project / "reports" / "progress.json")
    if progress.get("stage") not in (None, "", "Complete", "Failed", "Cancelled") and time.time() - float(progress.get("updated_at") or 0.0) < 600.0:
        return f"the project is being calculated ({progress.get('stage')})"
    return None


def planned_storeys(project: Path, state: DxfProjectState, las: Path) -> list[dict[str, Any]] | None:
    """The stored storeys without those the present detection drops, renamed; None when it drops none."""
    from samcloud.dxf.jobs import _detect_state_levels, _local_cameras, _read_analysis_preview, _same_height, preview_status
    from samcloud.scan_cad.project import is_combined, is_scan_project

    if is_scan_project(project) or is_combined(project):
        raise NotPossible("scans and captures with inside and outside sort their storeys in their own run")
    if (state.levels_meta or {}).get("source") == LEVELS_USER:
        raise NotPossible("the storeys were edited by hand; delete the wrong one on the DXF/IFC page")
    if preview_status(project, las) != "ok":
        raise NotPossible("the point cloud changed since the storeys were detected; run the DXF/IFC export again")
    xyz, classes = _read_analysis_preview(project / "products" / "dxf" / "preview.npz", float(state.scale.get("factor", 1.0)), LOGGER)
    found = _detect_state_levels(state, xyz, classes, cameras=_local_cameras(project, state))
    kept, stored = keep_storey_ids(state.levels, found), {str(level["id"]): level for level in state.levels}
    if not found or not all(str(level["id"]) in stored and all(_same_height(level.get(key), stored[str(level["id"])].get(key)) for key in ("floor_z", "ceiling_z"))
                            for level in kept):
        raise NotPossible("the detection finds other storeys, not only fewer; run the DXF/IFC export again")
    return kept if len(kept) < len(state.levels) else None


def _backup_sources(project: Path) -> list[Path]:
    """Everything the command writes or moves, without the large files that are only moved."""
    products, reports = project / "products", project / "reports"
    dxf = [path for path in (products / "dxf").iterdir() if path.name not in ("job.log", "job_status.json", "cancel.flag", "preview.npz")]
    bim = [path for path in (products / "bim").iterdir() if path.name != "openings_cache"] if (products / "bim").is_dir() else []
    ortho = [path for path in (products / "ortho").glob("*/*") if path.suffix in (".json", ".txt")]
    records = [path for name in ("ai_*", "photo_agreement_*.json", "auto_dxf.json", "dxf_run_metrics.json", "run_summary*.txt", "protocol_*") for path in reports.glob(name)]
    return [*dxf, *bim, *ortho, *records, *([products / "assistant"] if (products / "assistant").is_dir() else [])]


def _back_up(project: Path, target: Path) -> None:
    sources = [path.relative_to(project).as_posix() for path in _backup_sources(project)]
    for name in sources:
        source, copy = project / name, target / "before" / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, copy, copy_function=shutil.copy2)
        else:
            shutil.copy2(source, copy)
    _write(target / JOURNAL, json.dumps({"project": project.name, "copied": sources, **_started()}, indent=2))


def _move_all(source: Path, place: Path) -> None:
    """Move a file or folder; when something in a folder is in use, everything else of it (what stays is written over or
    named by :func:`_put_back`)."""
    from samcloud.dxf.jobs import replace_with_retry

    try:
        place.parent.mkdir(parents=True, exist_ok=True)
        replace_with_retry(source, place)
    except OSError:
        if source.is_dir():
            for child in sorted(source.iterdir()):
                _move_all(child, place / child.name)


def _put_back(source: Path, place: Path) -> list[Path]:
    """Copy a file or folder of the backup to its place; returns the files that could not be written."""
    failed: list[Path] = []
    if source.is_dir():
        place.mkdir(parents=True, exist_ok=True)
        for child in sorted(source.iterdir()):
            failed += _put_back(child, place / child.name)
        return failed
    try:
        place.parent.mkdir(parents=True, exist_ok=True)
        if not place.is_file() or place.read_bytes() != source.read_bytes():
            shutil.copy2(source, place)
    except OSError:
        failed.append(place)
    return failed


def undo(project: Path | str, target: Path | str, *, running: bool = False) -> None:
    """Put the project back as it was before the command; what the command wrote is kept in ``<target>/undone_<time>``.

    A file that is in use does not stop the others: :class:`UndoIncomplete` names it and the folder, and the next call goes on.
    ``running``: called by the job that is running."""
    project, target = Path(project).resolve(), Path(target).resolve()
    copied = _read(target / JOURNAL).get("copied")
    if not isinstance(copied, list) or project / "products" / "outdated_storeys" != target.parent:
        raise NotPossible(f"{target} is no backup of this project")
    if not running and (reason := _busy(project)):
        raise NotPossible(reason)
    _write(target / JOURNAL, json.dumps({**_read(target / JOURNAL), **_started()}, indent=2))
    undone = target / f"undone_{time.time_ns()}"
    for path in _backup_sources(project):
        _move_all(path, undone / path.relative_to(project))
    failed: list[Path] = []
    for path in sorted((target / "products" / "ortho").glob("*")):  # moved, not copied: large
        place = project / "products" / "ortho" / path.name
        _move_all(path, place)
        failed += [path] if path.is_file() or any(child.is_file() for child in path.rglob("*")) else []
    for name in copied:
        failed += _put_back(target / "before" / name, project / name)
    failed += [path for source in _backup_sources(project) for path in (source.rglob("*") if source.is_dir() else [source])
               if path.is_file() and not (target / "before" / path.relative_to(project)).exists()]  # written by the command, not moved
    if failed:
        raise UndoIncomplete(f"in use and not put back: {', '.join(str(path) for path in failed)}. Close them and run the command with --undo {target}; "
                             "that folder holds all files as they were.")
    _finish(target / JOURNAL)


def _edit_text(path: Path, change: Any) -> None:
    text = path.read_bytes().decode("utf-8")
    changed = change(text)
    if changed != text:
        _write(path, changed)


def _rename(project: Path, state: DxfProjectState, old: dict[str, Any], new: dict[str, Any]) -> None:
    """Give the finished plan of a storey its new name (before ``state`` with the new names is stored).

    The caches stay as fresh or as stale as they were: the name is part of the fingerprint of the orthophoto and through it
    of the segmentation and the plan, but changes no pixel and no line."""
    from dataclasses import replace

    from samcloud.assistant.paths import assistant_dir
    from samcloud.dxf.ai_review import STAMP_NAME
    from samcloud.dxf.jobs import _level_from_dict
    from samcloud.dxf.state import ortho_config_for
    from samcloud.ortho.build import ortho_fingerprint
    from samcloud.ortho.plan import clean_plan_fingerprint, load_clean_plan_settings
    from samcloud.ortho.segment import load_segment_result, segment_fingerprint

    level, storey, renamed = str(old["id"]), _level_from_dict(old), _level_from_dict(new)
    ortho, cache, assistant = project / "products" / "ortho" / level, project / "products" / "dxf" / level / "ortho", assistant_dir(project, level)
    plan = cache / "plan_model.json"
    used = Path(str(_read(ortho / "ortho.json").get("sparse_model_used") or ""))
    model = used if used.is_absolute() and used.is_dir() else None
    source, settings = state.segment_source, replace(load_clean_plan_settings(), segment_source=state.segment_source)

    def fingerprints(target: Any) -> list[Any]:
        """Functions of the present fingerprint of orthophoto, segmentation and plan, each made from the one before."""
        return [lambda: ortho_fingerprint(project, level=target, config=ortho_config_for(state), sparse_model=model),
                lambda: segment_fingerprint(project, level=target, source=source),
                lambda: clean_plan_fingerprint(project, target, settings)]

    segment = load_segment_result(project, storey, source)
    stored = [(ortho / "fingerprint.txt").read_text(encoding="utf-8").strip() if (ortho / "fingerprint.txt").is_file() else None,
              None if segment is None or segment.is_stale else segment.fingerprint, _read(cache / "result.json").get("settings_fingerprint")]
    fresh = []
    for value, present in zip(stored, fingerprints(storey)):
        if value is None or value != present():
            break  # out of date before: it stays so, and so does all that is made from it
        fresh.append(value)
    before = hashlib.sha256(plan.read_bytes()).hexdigest()
    texts = [path for folder in (ortho, cache, assistant) if folder.is_dir() for path in sorted(folder.iterdir()) if path.suffix in (".json", ".txt")]
    for value, present in zip(fresh, fingerprints(renamed)):
        current = present()
        for path in texts:
            _edit_text(path, lambda text: text.replace(value, current))
    field = re.compile(r'("level_name"\s*:\s*)' + re.escape(json.dumps(str(old["name"]))))
    for path in (cache / "result.json", plan, cache / "plan_model_pass1.json", assistant / "plan_model.base.json"):
        if path.is_file():
            _edit_text(path, lambda text: field.sub(lambda match: match.group(1) + json.dumps(str(new["name"])), text, count=1))
            if _read(path).get("level_name") != str(new["name"]):
                raise RuntimeError(f"the storey name in {path} could not be changed")
    after = hashlib.sha256(plan.read_bytes()).hexdigest()
    for path in (assistant / "state.json", project / "reports" / STAMP_NAME):  # the edits and the AI review belong to this plan
        if path.is_file():
            _edit_text(path, lambda text: text.replace(before, after))


def drop_storeys(project: Path | str, *, dry_run: bool = False) -> dict[str, Any]:
    """The command of the module docstring.  Raises :class:`NotPossible` with nothing changed; after any other error the
    project is put back as it was."""
    from samcloud.app.dxf_controller import DxfPageController
    from samcloud.assistant.storeys import save_storeys
    from samcloud.bim.building_export import export_building_ifc
    from samcloud.dxf.cancel import CancelToken
    from samcloud.dxf.jobs import exported_file_language, run_export, run_export_ifc
    from samcloud.dxf.state import mark_levels_detected

    project = Path(project).resolve()
    if reason := _busy(project):
        raise NotPossible(reason)
    if dry_run and (unfinished := _unfinished(project)):
        return {"status": "unfinished", "backup": [str(path.parent) for path in unfinished], "next": "without --dry-run this is put in order first"}
    repaired = repair_storeys(project)
    controller = DxfPageController(project)
    state, las = controller.state, controller.las_path
    if las is None or not state.levels or controller.mode != "indoor":
        raise NotPossible("no storeys are stored")
    kept = planned_storeys(project, state, Path(las))
    if kept is None:
        return {"status": "nothing to do", **({"repaired": repaired} if repaired else {}), "storeys": [level["name"] for level in state.levels]}
    before = [dict(level) for level in state.levels]
    old = {str(level["id"]): level for level in before}
    gone = [level for level in before if level["id"] not in {item["id"] for item in kept}]
    result: dict[str, Any] = {
        "status": "planned", "dropped": [{key: level[key] for key in ("id", "name", "floor_z")} for level in gone],
        "kept": [{"id": level["id"], "old_name": old[str(level["id"])]["name"], "name": level["name"]} for level in kept]}
    missing = [str(level["name"]) for level in before if level in [old[str(item["id"])] for item in kept]
               and not all((project / "products" / "dxf" / str(level["id"]) / "ortho" / name).is_file() for name in ("result.json", "plan_model.json"))]
    if missing:
        raise NotPossible(f"storey {', '.join(missing)} has no finished plan yet")
    if reason := _busy(project):
        raise NotPossible(reason)
    if repaired:
        result["repaired"] = repaired
    refuse_files_in_use(project, [*_backup_sources(project), *(project / "products" / kind / str(level["id"]) for level in gone for kind in PRODUCTS)])
    if dry_run:
        return result

    target = _new_folder(project)
    _back_up(project, target)
    result["backup"] = str(target)
    try:
        renamed = [level for level in kept if old[str(level["id"])]["name"] != level["name"]]
        languages = {}
        for level in renamed:
            name = f"{sanitize_dxf_name(project.name)}_{sanitize_dxf_name(str(old[str(level['id'])]['name']))}_clean.dxf"
            languages[level["id"]] = exported_file_language(project, project / "products" / "dxf" / "export" / name)
            _rename(project, state, old[str(level["id"])], level)
        state.previous_levels = {"levels": before, "levels_meta": state.levels_meta, "reason": "ground outdoors is no storey", "replaced_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        state.levels = kept
        mark_levels_detected(state, las)
        started = min((path.stat().st_mtime for level in gone for kind in PRODUCTS
                       for path in (project / "products" / kind / str(level["id"])).rglob("*") if path.is_file()), default=time.time())
        save_storeys(project, state, before)
        set_storeys_aside(project, before, kept, target)
        for path in (project / "reports").glob("protocol_*.pdf"):  # made while the wrong storey was there
            if path.stat().st_mtime >= started:
                (target / "reports").mkdir(parents=True, exist_ok=True)
                os.replace(path, target / "reports" / path.name)

        def progress(_fraction: float, _stage: str) -> None:
            return None

        for level in renamed:
            run_export(project, Path(las), str(level["id"]), progress, CancelToken(), LOGGER, mode="indoor", variant="ortho",
                       language=languages[level["id"]], allow_stale_plan=True)
            run_export_ifc(project, Path(las), str(level["id"]), progress, CancelToken(), LOGGER, mode="indoor")
        if not renamed:
            export_building_ifc(project)
        _check(project, kept, gone)
        _finish(target / JOURNAL)
    except BaseException as error:
        LOGGER.error(f"The storeys could not be dropped; the project is put back as it was. Backup: {target}")
        error.add_note(f"Backup: {target}")
        undo(project, target)
        raise
    try:
        from samcloud.report.generate import generate_protocol

        result["protocol"] = str(generate_protocol(project))
    except Exception as error:  # noqa: BLE001 - it can be made again on the start page
        result["protocol_error"] = f"{type(error).__name__}: {error}"
    return {**result, "status": "done"}


def _check(project: Path, kept: list[dict[str, Any]], gone: list[dict[str, Any]]) -> None:
    """The building model shows exactly the kept storeys and every one of them has its drawing."""
    shown = _read(project / "products" / "bim" / "building" / "building.json")
    if shown.get("levels") != [level["id"] for level in kept] or shown.get("outdated"):
        raise RuntimeError(f"the building model shows {shown.get('levels')}, expected {[level['id'] for level in kept]}")
    folder = project / "products" / "dxf" / "export"
    lost = [str(level["name"]) for level in kept if not (folder / f"{sanitize_dxf_name(project.name)}_{sanitize_dxf_name(str(level['name']))}_clean.dxf").is_file()]
    left = [str(path) for level in gone for kind in PRODUCTS if (path := project / "products" / kind / str(level["id"])).exists()]
    if lost or left:
        raise RuntimeError(f"drawings missing: {lost}, files left over: {left}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Drop storeys the present detection no longer finds from a finished project and keep the finished storeys")
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true", help="only print what would be done")
    parser.add_argument("--undo", type=Path, default=None, help="put the project back from this folder below products/outdated_storeys")
    args = parser.parse_args(argv)
    if not LOGGER.handlers:
        LOGGER.addHandler(logging.StreamHandler(sys.stderr))
        LOGGER.setLevel(logging.INFO)
    try:
        if args.undo is not None:
            undo(args.project, args.undo)
            result: dict[str, Any] = {"status": "undone"}
        else:
            result = drop_storeys(args.project, dry_run=args.dry_run)
    except NotPossible as error:
        print(json.dumps({"status": "not possible", "reason": str(error)}, indent=2, ensure_ascii=False))
        return 2
    except UndoIncomplete as error:
        print(json.dumps({"status": "not put back completely", "reason": str(error)}, indent=2, ensure_ascii=False))
        return 1
    except Exception as error:  # noqa: BLE001 - the project is as it was; the note names the backup
        LOGGER.exception("failed")
        print(json.dumps({"status": "failed, the project is as it was", "reason": f"{type(error).__name__}: {error}",
                          "notes": getattr(error, "__notes__", [])}, indent=2, ensure_ascii=False))
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
