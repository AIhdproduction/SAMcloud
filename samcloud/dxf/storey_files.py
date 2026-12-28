# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Storeys that a better detection no longer finds: their files go aside, the finished storeys stay finished.

A new detection does this itself (:func:`samcloud.dxf.jobs.run_levels`), but computes every storey again.  For a finished
project whose other storeys are right this command only drops the wrong storeys, renames the others and writes DXF, IFC, building
model and protocol again from the finished plans with their accepted AI edits.  No orthophoto, no plan, no AI review, no GPU::

    python -m samcloud.dxf.storey_files --project <project directory> [--dry-run]
    python -m samcloud.dxf.storey_files --project <project directory> --undo <folder the first call printed>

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
from pathlib import Path
from typing import Any

from samcloud.dxf.state import LEVELS_DETECTED, LEVELS_USER, DxfProjectState, load_state, save_state
from samcloud.dxf.writer import sanitize_dxf_name

LOGGER = logging.getLogger("samcloud.dxf.jobs")
JOURNAL = "journal.json"
STOREYS = "storeys.json"
PRODUCTS = ("dxf", "bim", "ortho")
REPORT_LISTS = ("levels", "ai_review", "failed_levels", "levels_updated", "ai_review_incomplete")


def keep_storey_ids(before: list[dict[str, Any]], found: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """``found`` with the ids of ``before`` when the detection only drops storeys, else None.

    Plans, orthophotos and AI edits are filed under the id and measured from floor and ceiling: a storey that is the same
    keeps them when a storey below it disappears.  The names are those of the new detection."""
    from samcloud.dxf.jobs import _same_height

    result: list[dict[str, Any]] = []
    for level in found:
        same = [old for old in before if all(_same_height(old.get(key), level.get(key)) for key in ("floor_z", "ceiling_z"))]
        if len(same) != 1 or any(same[0]["id"] == other["id"] for other in result):
            return None
        result.append({**same[0], "name": level["name"]})
    return result if result and len(result) < len(before) else None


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
    """What the AI steps reported on one storey: ``reports/ai_<kind>_<id>.json`` and ``reports/ai_<kind>/<id>``."""
    reports = project / "reports"
    return [*sorted(reports.glob(f"ai_*_{level}.json")), *(path for path in sorted(reports.glob(f"ai_*/{level}*")) if path.name.split(".")[0] == level)]


def _new_folder(project: Path) -> Path:
    folder = project / "products" / "outdated_storeys" / time.strftime("%Y%m%d_%H%M%S")
    names = [folder, *(folder.with_name(f"{folder.name}_{number}") for number in range(2, 1000))]
    return next(path for path in names if not path.exists())  # two detections within one second


def latest_folder(project: Path | str) -> str | None:
    """The newest folder of storeys put aside, relative to the project; the page tells the user when there is a new one."""
    folders = [path for path in (Path(project) / "products" / "outdated_storeys").glob("*") if path.is_dir()]
    return max(folders, key=lambda path: path.stat().st_ctime_ns).relative_to(project).as_posix() if folders else None


def keep_replaced_storeys(project: Path | str, before: list[dict[str, Any]], levels_meta: dict[str, Any] | None, after: list[dict[str, Any]]) -> Path | None:
    """Write down the storeys a new detection replaces, before it does: every time, unlike ``state.previous_levels``, which
    holds only the last ones.  Returns the folder; None when the same detected storeys are found again."""
    gone, names = _changes(before, after)
    if not before or not (gone or names or (levels_meta or {}).get("source") != LEVELS_DETECTED):
        return None
    folder = _new_folder(Path(project))
    folder.mkdir(parents=True)
    _write(folder / STOREYS, json.dumps({"levels": before, "levels_meta": levels_meta}, indent=2, ensure_ascii=False))
    return folder


def set_storeys_aside(project: Path | str, before: list[dict[str, Any]], after: list[dict[str, Any]], target: Path | None = None) -> Path | None:
    """Move the files of the storeys of ``before`` that are gone in ``after`` to ``products/outdated_storeys/<time>`` and take
    them out of the reports (which are copied to ``records`` there first); exports under the old name of a renamed storey go too.
    Returns the folder, None without any file.

    The edits, requests and chat of such a storey are moved by :func:`samcloud.assistant.storeys.save_storeys`."""
    from samcloud.dxf.jobs import replace_with_retry

    project = Path(project)
    gone, names = _changes(before, after)
    exports = _exports(project, names)
    moves = [path for level in sorted(gone) for path in (*(project / "products" / kind / level for kind in PRODUCTS), *_report_files(project, level)) if path.exists()]
    target = target or _new_folder(project)
    for path in [*moves, *exports]:
        place = target / path.relative_to(project)
        place.parent.mkdir(parents=True, exist_ok=True)
        replace_with_retry(path, place)
    _clean_records(project, gone, {path.name for path in exports}, target / "records")
    return target if moves or exports else None


def _clean_records(project: Path, gone: set[str], files: set[str], copies: Path) -> None:
    """Take storeys and exported files out of the records that cover several of them; ``copies`` gets the records as they were."""
    def rewrite(path: Path, data: dict[str, Any]) -> None:
        copies.mkdir(parents=True, exist_ok=True)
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


class NotPossible(RuntimeError):
    """The command cannot help this project; nothing was changed."""


def _busy(project: Path) -> str | None:
    from samcloud.dxf.job_runner import DxfJobRunner

    if DxfJobRunner(project).is_running():
        return "a DXF/IFC job is running"
    progress = _read(project / "reports" / "progress.json")
    if progress.get("stage") not in (None, "", "Complete", "Failed", "Cancelled") and time.time() - float(progress.get("updated_at") or 0.0) < 600.0:
        return f"the project is being calculated ({progress.get('stage')})"
    return None


def planned_storeys(project: Path, state: DxfProjectState, las: Path) -> list[dict[str, Any]] | None:
    """The stored storeys without those the present detection drops, renamed; None when it finds the stored ones."""
    from samcloud.dxf.jobs import _detect_state_levels, _local_cameras, _read_analysis_preview, preview_status
    from samcloud.scan_cad.project import is_combined, is_scan_project

    if is_scan_project(project) or is_combined(project):
        raise NotPossible("scans and captures with inside and outside sort their storeys in their own run")
    if (state.levels_meta or {}).get("source") == LEVELS_USER:
        raise NotPossible("the storeys were edited by hand; delete the wrong one on the DXF/IFC page")
    if preview_status(project, las) != "ok":
        raise NotPossible("the point cloud changed since the storeys were detected; run the DXF/IFC export again")
    xyz, classes = _read_analysis_preview(project / "products" / "dxf" / "preview.npz", float(state.scale.get("factor", 1.0)), LOGGER)
    found = _detect_state_levels(state, xyz, classes, cameras=_local_cameras(project, state))
    kept = keep_storey_ids(state.levels, found)
    if kept is None and [(level["floor_z"], level["ceiling_z"]) for level in found] != [(level["floor_z"], level["ceiling_z"]) for level in state.levels]:
        raise NotPossible("the detection finds other storeys, not only fewer; run the DXF/IFC export again")
    return kept


def _backup_sources(project: Path) -> list[Path]:
    """Everything the command writes or moves, without the large files that are only moved."""
    products, reports = project / "products", project / "reports"
    dxf = [path for path in (products / "dxf").iterdir() if path.name not in ("job.log", "preview.npz")]
    bim = [path for path in (products / "bim").iterdir() if path.name != "openings_cache"] if (products / "bim").is_dir() else []
    ortho = [path for path in (products / "ortho").glob("*/*") if path.suffix in (".json", ".txt")]
    records = [path for name in ("ai_*", "auto_dxf.json", "dxf_run_metrics.json", "run_summary*.txt", "protocol_*") for path in reports.glob(name)]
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
    _write(target / JOURNAL, json.dumps({"project": project.name, "copied": sources}, indent=2))


def undo(project: Path | str, target: Path | str) -> None:
    """Put the project back as it was before the command; what the command wrote is kept in ``<target>/undone_<time>``."""
    from samcloud.dxf.jobs import replace_with_retry

    project, target = Path(project).resolve(), Path(target).resolve()
    copied = _read(target / JOURNAL).get("copied")
    if not isinstance(copied, list) or project / "products" / "outdated_storeys" != target.parent:
        raise NotPossible(f"{target} is no backup of this project")
    if reason := _busy(project):
        raise NotPossible(reason)
    undone = target / f"undone_{time.time_ns()}"
    for path in _backup_sources(project):
        place = undone / path.relative_to(project)
        place.parent.mkdir(parents=True, exist_ok=True)
        replace_with_retry(path, place)
    for path in sorted((target / "products" / "ortho").glob("*")):  # moved, not copied: large
        place = project / "products" / "ortho" / path.name
        if not place.exists():
            replace_with_retry(path, place)
    for name in copied:
        source, place = target / "before" / name, project / name
        place.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, place, dirs_exist_ok=True)
        else:
            shutil.copy2(source, place)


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
    controller = DxfPageController(project)
    state, las = controller.state, controller.las_path
    if las is None or not state.levels or controller.mode != "indoor":
        raise NotPossible("no storeys are stored")
    kept = planned_storeys(project, state, Path(las))
    if kept is None:
        return {"status": "nothing to do", "storeys": [level["name"] for level in state.levels]}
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
    if dry_run:
        return result

    target = project / "products" / "outdated_storeys" / time.strftime("%Y%m%d_%H%M%S")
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
    except BaseException:
        LOGGER.error("The storeys could not be dropped; the project is put back as it was.")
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
        print(json.dumps({"status": "not possible", "reason": str(error)}, indent=2))
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
