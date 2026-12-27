# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""DXF per storey, site plan and one IFC of a classified scan::

    python -m samcloud.scan_cad.run --project <project> [--las <classified cloud>] [--levels level_1,level_2]

Steps: storeys (whole cloud as preview), one cloud per storey, the normal DXF/IFC job per storey in its own process (three at
a time), the outdoor chain on the outdoor zone, the combined building IFC.  Report: ``reports/scan_cad.json``, written after
every step: an interrupted run started again with the same cloud, code and configuration goes on where it stopped."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from samcloud.core.paths import CONFIG_DIRECTORY
from samcloud.scan_cad.photo_openings import photo_fingerprint
from samcloud.scan_cad.project import MANIFEST, SCAN_VIEWS, activate_scan_profile, clouds_dir, file_stamp, is_scan_project, read_manifest

PARALLEL = 3  # storeys at a time, up to 10 GB each
PART_OF_RUN_ENV = "SAMCLOUD_SCAN_RUN"  # the storey jobs leave the building IFC to the end of the run


def _job(project: Path, source: Path, action: str, *arguments: str) -> None:
    from samcloud.dxf.job_runner import LANGUAGE_ACTIONS, dxf_text_language

    if action in LANGUAGE_ACTIONS and (language := dxf_text_language()):  # DXF texts as in the jobs of the DXF page
        arguments += ("--lang", language)
    subprocess.run([sys.executable, "-m", "samcloud.dxf.jobs", action, "--project", str(project), "--las", str(source), "--mode", "indoor", *arguments],
                   check=True, env={**os.environ, PART_OF_RUN_ENV: "1"})


def split_project(project: Path, source: Path) -> dict[str, Any]:
    """Storey clouds of the detected storeys (:func:`samcloud.scan_cad.split.split_storeys`)."""
    from samcloud.dxf.las_source import read_las_info
    from samcloud.dxf.state import load_state
    from samcloud.scan_cad.split import split_storeys

    return split_storeys(project, source, plan_frame(project, source), load_state(project).levels, read_las_info(source).bounds)


def refresh_storey_clouds(project: Path, source: Path) -> bool:
    """Split the scan again when its storey clouds were written by an older version; True when that was done."""
    from samcloud.scan_cad.split import clouds_state

    if clouds_state(project, source) != "old":
        return False
    print("The storey clouds are from an older version: the scan is split into storeys again", flush=True)
    split_project(project, source)
    return True


def plan_frame(project: Path, source: Path) -> Any:
    from samcloud.dxf.las_source import read_las_info
    from samcloud.dxf.state import load_state, plan_settings_for

    return plan_settings_for(load_state(project), None, base_frame=read_las_info(source).frame, project_directory=project).frame


def _run_key(project: Path, source: Path) -> str:
    """Digest of everything a step reads: the cloud, the stations, their stored masks, the code and the configuration."""
    digest = hashlib.sha256(json.dumps([str(source.resolve()), file_stamp(source)]).encode())
    package = CONFIG_DIRECTORY.parent / "samcloud"
    files = [project.joinpath(*SCAN_VIEWS), project / "products" / "scan_origin.json", *sorted(package.rglob("*.py")),
             *sorted(path for path in CONFIG_DIRECTORY.iterdir() if path.suffix in (".yaml", ".yml", ".json"))]
    for path in files:
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    digest.update((photo_fingerprint(project) or "").encode())
    return digest.hexdigest()


def changed_storeys(old: dict[str, Any], levels: list[dict[str, Any]]) -> dict[str, str]:
    """Ids of the last split (``levels`` of its manifest) that no longer name the same storey, each with the reason."""
    from samcloud.dxf.jobs import LEVEL_RENUMBERED_M

    floors, now = {level: float(entry["floor_z"]) for level, entry in old.items()}, {str(level["id"]): level for level in levels}
    changed = {}
    for level, floor in floors.items():
        if level not in now:
            changed[level] = f"storey {old[level].get('name')} (floor {floor:.2f}) was not found again"
            continue
        new = float(now[level]["floor_z"])
        if abs(new - floor) > LEVEL_RENUMBERED_M or min(floors, key=lambda other: abs(floors[other] - new)) != level:
            changed[level] = f"was storey {old[level].get('name')} (floor {floor:.2f}), now {now[level].get('name')} (floor {new:.2f})"
    return changed


def set_aside_changed_storeys(project: Path) -> dict[str, Any] | None:
    """Move away what belongs to a storey whose id changed: nothing is deleted, but the user's edits must not act on another
    storey and its drawings must not look current.  Called before the new split.

    Edits, requests and chat go where those of a deleted storey go (``products/assistant/deleted/<id>_<time_ns>``), drawings to
    ``products/outdated_storeys/<time>``."""
    from samcloud.bim.building_export import load_level_plan
    from samcloud.dxf.jobs import export_manifest_path, replace_with_retry
    from samcloud.dxf.state import load_state
    from samcloud.dxf.writer import sanitize_dxf_name

    old, products, levels = read_manifest(project).get("levels") or {}, project / "products", load_state(project).levels
    changed, now = changed_storeys(old, levels), {str(level["id"]): level.get("name") for level in levels}
    moves = [products / kind / level for level in changed for kind in ("dxf", "bim")]
    renamed = [level for level in old if level in changed or old[level].get("name") != now[level]]
    labels = {str(name) for level in renamed for name in (old[level].get("name"), getattr(load_level_plan(project, level), "level_name", None)) if name}
    names = {f"{sanitize_dxf_name(project.name)}_{sanitize_dxf_name(label)}{part}.dxf" for label in labels for part in ("", "_3d", "_clean")}
    exports = [path for path in (products / "dxf" / "export").glob("*.dxf*") if path.name.split(".dxf")[0] + ".dxf" in names]
    last = export_manifest_path(project)
    if last.is_file() and {Path(name).name for name in _read_report(last).get("files") or []} & names:
        exports.append(last)
    target = products / "outdated_storeys" / time.strftime("%Y%m%d_%H%M%S")
    drawings = {path: target / path.relative_to(products) for path in moves + exports if path.exists()}
    folders = {level: products / "assistant" / "deleted" / f"{level}_{time.time_ns()}" for level in changed if (products / "assistant" / level).is_dir()}
    for path, place in [*((products / "assistant" / level, folder) for level, folder in folders.items()), *drawings.items()]:
        place.parent.mkdir(parents=True, exist_ok=True)
        try:
            replace_with_retry(path, place)
        except PermissionError as error:
            raise RuntimeError(f"{path} belongs to another storey now and is in use; close it and start the run again") from error
    # All that went aside since the last split: the storey detection moves edits itself, and an aborted run may have moved some.
    split = (clouds_dir(project) / MANIFEST).stat().st_mtime_ns if old else 0
    kept = {folder: folder.name.rpartition("_") for folder in sorted((products / "assistant" / "deleted").glob("*_*/")) if (folder / "edits.json").is_file()}
    edits = {level: str(folder) for folder, (level, _, moved) in kept.items() if old and moved.isdigit() and int(moved) > split}
    if not drawings and not folders and not edits:
        return None
    return {"levels": changed, "edits_not_applied": edits, "drawings": str(target) if drawings else None}


def _read_report(target: Path) -> dict[str, Any]:
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def unknown_storeys(project: Path, levels: list[str] | None) -> str | None:
    """What is wrong with the chosen storeys, None when the last full run split all of them."""
    stored = read_manifest(project).get("levels") or {}
    unknown = [name for name in levels or () if name not in stored]
    if not unknown:
        return None
    if not stored:
        return "--levels needs the storeys of a complete run: start once without --levels"
    return f"unknown storey {', '.join(unknown)}; this project has {', '.join(f'{name} ({entry.get("name")})' for name, entry in stored.items())}"


def photo_walls_warning(project: Path, level: str) -> str | None:
    result = _read_report(project / "products" / "dxf" / level / "ortho" / "result.json")
    if not (result.get("fingerprint_inputs") or {}).get("scan_walls_missing"):
        return None
    return "walls from the photo detection: no scanner or camera position fits this storey"


def run(project: Path, source: Path, levels: list[str] | None = None) -> dict[str, Any]:
    from samcloud.bim.building_export import export_building_ifc
    from samcloud.scan_cad.outdoor import run_site, write_site_project
    from samcloud.scan_cad.split import clouds_state

    if not is_scan_project(project):
        raise ValueError(f"{project} is no scan project (products/scan_views.json is missing)")
    if problem := unknown_storeys(project, levels):
        raise ValueError(problem)
    activate_scan_profile(project)
    target, key, lock = project / "reports" / "scan_cad.json", _run_key(project, source), threading.Lock()
    report = _read_report(target)
    if report.get("key") != key:
        unfinished = {name: report[name] for name in ("outdated_storeys",) if name in report and "building" not in report}
        report = {"key": key, **unfinished}  # the notice of an aborted run is still to be told
    if levels:  # chosen storeys are always computed again, in the storeys of the last full run
        report["levels"] = {name: state for name, state in report.get("levels", {}).items() if name not in levels}
        report["warnings"] = {name: text for name, text in report.get("warnings", {}).items() if name not in levels}
    report = {"levels": {}, "seconds": {}, **report}

    def note(name: str, started: float, **values: Any) -> None:
        with lock:
            report["seconds"][name] = round(time.perf_counter() - started, 1)
            for field, value in values.items():
                report[field] = {**report[field], **value} if isinstance(report.get(field), dict) and isinstance(value, dict) else value
            save()

    def save() -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(".scan_cad.tmp.json")
        temporary.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        os.replace(temporary, target)

    if levels is None and not (report.get("clouds") == "done" and (clouds_dir(project) / MANIFEST).is_file()):
        started = time.perf_counter()
        _job(project, source, "prepare_levels")
        if aside := set_aside_changed_storeys(project):
            report["outdated_storeys"] = aside
            print(f"Storeys changed, their old edits and drawings are kept: {aside}", flush=True)
        note("storeys", started)
        started = time.perf_counter()
        if clouds_state(project, source) != "current":  # new rules for walls and rooms need no new clouds
            split_project(project, source)
        note("split", started, clouds="done")
    else:
        started = time.perf_counter()
        if refresh_storey_clouds(project, source):
            note("split", started)

    def storey(level: str) -> None:
        started = time.perf_counter()
        begun = report["levels"].get(level) == "running"
        note(level, started, levels={level: "running"})
        arguments = ("run_all", "--level", level, "--source", "pointcloud", "--ai-review", "0")
        try:
            try:
                _job(project, source, *arguments, *(() if begun else ("--force",)))
            except subprocess.CalledProcessError:  # goes on after the last finished step: another storey's job may have held a shared file
                _job(project, source, *arguments)
            state = "done"
            if warning := photo_walls_warning(project, level):
                note(level, started, warnings={level: warning})
        except subprocess.CalledProcessError as error:  # one failed storey must not cost the others
            state = f"failed (exit {error.returncode})"
        note(level, started, levels={level: state})

    entries = read_manifest(project)["levels"]
    todo = [level for level in levels or entries if report["levels"].get(level) != "done"]
    with ThreadPoolExecutor(PARALLEL) as pool:  # the largest first
        list(pool.map(storey, sorted(todo, key=lambda level: -int(entries.get(level, {}).get("points", 0)))))
    if levels is None and (report.get("outdoor") in (None, "running") or str(report["outdoor"]).startswith("failed")):
        started, resume = time.perf_counter(), report.get("outdoor") == "running"
        try:
            if resume or write_site_project(project, plan_frame(project, source)):
                note("outdoor", started, outdoor="running")
                result: Any = run_site(project, resume=resume)
            else:
                result = "no outdoor zone"
        except (RuntimeError, subprocess.CalledProcessError) as error:
            result = f"failed: {error}"
        note("outdoor", started, outdoor=result)
    started = time.perf_counter()
    building = export_building_ifc(project)
    report.pop("building", None)
    note("building", started, building=building)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--las", type=Path, help="classified cloud (default products/classified/classified.las)")
    parser.add_argument("--levels", help="only these storeys of the last full run, comma separated; their clouds are split again when an older version wrote them")
    args = parser.parse_args(argv)
    source = args.las or args.project / "products" / "classified" / "classified.las"
    if not source.is_file():
        parser.error(f"{source} does not exist")
    levels = [name.strip() for name in args.levels.split(",")] if args.levels else None
    if problem := unknown_storeys(args.project, levels):
        parser.error(problem)
    report = run(args.project, source, levels)
    failed = [level for level, state in report["levels"].items() if state != "done"]
    if str(report.get("outdoor", "")).startswith("failed"):
        failed.append("outdoor")
    print(json.dumps({"levels": report["levels"], "warnings": report.get("warnings", {}), "outdated_storeys": report.get("outdated_storeys"), "outdoor": report.get("outdoor"), "seconds": report["seconds"]}, default=str))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
