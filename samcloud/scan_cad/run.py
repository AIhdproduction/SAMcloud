# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""DXF per storey, site plan and one IFC of a classified scan::

    python -m samcloud.scan_cad.run --project <project> [--las <classified cloud>] [--levels level_1,level_2]

Steps: storeys (whole cloud as preview), one cloud per storey, the normal DXF/IFC job per storey in its own process, the
outdoor chain on the outdoor zone, the combined building IFC.  Report: ``reports/scan_cad.json``."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from samcloud.scan_cad.project import activate_scan_profile, is_scan_project, read_manifest


def _job(project: Path, source: Path, action: str, *arguments: str) -> None:
    subprocess.run([sys.executable, "-m", "samcloud.dxf.jobs", action, "--project", str(project), "--las", str(source), "--mode", "indoor", *arguments],
                   check=True)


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


def run(project: Path, source: Path, levels: list[str] | None = None) -> dict[str, Any]:
    from samcloud.bim.building_export import export_building_ifc
    from samcloud.scan_cad.outdoor import run_site, write_site_project

    if not is_scan_project(project):
        raise ValueError(f"{project} is no scan project (products/scan_views.json is missing)")
    activate_scan_profile(project)
    report: dict[str, Any] = {"levels": {}, "seconds": {}}
    started = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal started
        report["seconds"][name], started = round(time.perf_counter() - started, 1), time.perf_counter()

    if levels is None:  # a run of chosen storeys keeps the storeys and clouds of the last full run
        _job(project, source, "prepare_levels")
        lap("storeys")
        split_project(project, source)
        lap("split")
    for level in levels or sorted(read_manifest(project)["levels"], key=lambda key: int(key.rsplit("_", 1)[-1])):
        try:  # one failed storey must not cost the others
            _job(project, source, "run_all", "--level", level, "--source", "pointcloud", "--force", "--ai-review", "0")
            report["levels"][level] = "done"
        except subprocess.CalledProcessError as error:
            report["levels"][level] = f"failed (exit {error.returncode})"
        lap(level)
    if levels is None:
        try:
            report["outdoor"] = run_site(project) if write_site_project(project, plan_frame(project, source)) else "no outdoor zone"
        except (RuntimeError, subprocess.CalledProcessError) as error:
            report["outdoor"] = f"failed: {error}"
        lap("outdoor")
    report["building"] = export_building_ifc(project)
    lap("building")
    target = project / "reports" / "scan_cad.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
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
    report = run(args.project, source, args.levels.split(",") if args.levels else None)
    failed = [level for level, state in report["levels"].items() if state != "done"]
    if str(report.get("outdoor", "")).startswith("failed"):
        failed.append("outdoor")
    print(json.dumps({"levels": report["levels"], "outdoor": report.get("outdoor"), "seconds": report["seconds"]}, default=str))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
