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
from samcloud.scan_cad.project import MANIFEST, SCAN_VIEWS, activate_scan_profile, clouds_dir, file_stamp, is_scan_project, read_manifest

PARALLEL = 3  # storeys at a time, up to 10 GB each
PART_OF_RUN_ENV = "SAMCLOUD_SCAN_RUN"  # the storey jobs leave the building IFC to the end of the run


def _job(project: Path, source: Path, action: str, *arguments: str) -> None:
    subprocess.run([sys.executable, "-m", "samcloud.dxf.jobs", action, "--project", str(project), "--las", str(source), "--mode", "indoor", *arguments],
                   check=True, env={**os.environ, PART_OF_RUN_ENV: "1"})


def split_project(project: Path, source: Path) -> dict[str, Any]:
    """Storey clouds of the detected storeys (:func:`samcloud.scan_cad.split.split_storeys`)."""
    from samcloud.dxf.las_source import read_las_info
    from samcloud.dxf.state import load_state
    from samcloud.scan_cad.split import split_storeys

    return split_storeys(project, source, plan_frame(project, source), load_state(project).levels, read_las_info(source).bounds)


def plan_frame(project: Path, source: Path) -> Any:
    from samcloud.dxf.las_source import read_las_info
    from samcloud.dxf.state import load_state, plan_settings_for

    return plan_settings_for(load_state(project), None, base_frame=read_las_info(source).frame, project_directory=project).frame


def _run_key(project: Path, source: Path) -> str:
    """Digest of everything a step reads: the cloud, the stations, the code and the configuration."""
    digest = hashlib.sha256(json.dumps([str(source.resolve()), file_stamp(source)]).encode())
    package = CONFIG_DIRECTORY.parent / "samcloud"
    files = [project.joinpath(*SCAN_VIEWS), project / "products" / "scan_origin.json", *sorted(package.rglob("*.py")),
             *sorted(path for path in CONFIG_DIRECTORY.iterdir() if path.suffix in (".yaml", ".yml", ".json"))]
    for path in files:
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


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

    if not is_scan_project(project):
        raise ValueError(f"{project} is no scan project (products/scan_views.json is missing)")
    if problem := unknown_storeys(project, levels):
        raise ValueError(problem)
    activate_scan_profile(project)
    target, key, lock = project / "reports" / "scan_cad.json", _run_key(project, source), threading.Lock()
    report = _read_report(target)
    if report.get("key") != key:
        report = {"key": key}
    if levels:  # chosen storeys are always computed again, with the clouds of the last full run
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
        note("storeys", started)
        started = time.perf_counter()
        split_project(project, source)
        note("split", started, clouds="done")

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
    parser.add_argument("--levels", help="only these storeys, comma separated, with the storey clouds of the last full run")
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
    print(json.dumps({"levels": report["levels"], "warnings": report.get("warnings", {}), "outdoor": report.get("outdoor"), "seconds": report["seconds"]}, default=str))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
