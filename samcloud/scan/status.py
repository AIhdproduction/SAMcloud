# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""What the app shows of ``products/scan_run.json``, the record that ``scan.run`` keeps of its stages."""

import json
from pathlib import Path

STATE = "scan_run.json"
# Workflow step of the start page -> stages whose failure does not end the run
STEPS = {"refinement": ("Viewer cloud", "Privacy masks", "Checkpoints", "3D lines"),
         "export": ("Full resolution cloud",), "dxf": ("DXF/IFC", "AI review")}


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def stages(project: Path | str) -> dict[str, dict]:
    return read_json(Path(project) / "products" / STATE).get("stages") or {}


def full_cloud(project: Path | str) -> tuple[Path | None, dict]:
    """Folder of the cloud in full resolution (None before the first classification) and its ``scan_full.json``."""
    products = Path(project) / "products"
    tiling = read_json(products / STATE).get("tiling")
    if not tiling or not (products / "scan_classes" / tiling / "report.json").is_file():
        return None, {}
    folder = products / "scan_classes" / tiling / "scan_full"
    return folder, read_json(folder / "scan_full.json")


def problems(project: Path | str, step: str) -> dict[str, dict]:
    """Stages of a workflow step that ended with an error: ``error`` and, for DXF/IFC, ``finished`` and ``failed`` parts."""
    found = {name: entry for name, entry in stages(project).items() if name in STEPS.get(step, ()) and entry.get("error")}
    if step == "export" and full_cloud(project)[1].get("state") == "complete":  # exported from the start page since
        found = {}
    return found
