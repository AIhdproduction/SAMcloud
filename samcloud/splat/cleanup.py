# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Removes what a finished splat run no longer needs from its own ``products/splat/work``.

Only names the splat step writes itself are removed; everything else there stays, and links are neither followed nor
removed. The project setting ``storage.keep_processing_cache`` keeps all of it.

Kept: ``labels`` (the SAM result, small and slow to make), ``mirrors`` (small; the project removes its own), ``survey*.json`` (the estimate in the app), ``plan_*.json``,
``steps.json``, the small job files and ``logs``. Another quality makes the rest again."""

from __future__ import annotations

import os
import re
from pathlib import Path

from samcloud.core.storage import remove_generated, storage_settings
from samcloud.splat import meta

_OWN = re.compile("|".join((
    r"labels/\d{5}\.png",  # of earlier versions: named by position, not by photo
    r"(even|masks)/\d{5}\.(jpg|png)(\.tmp)?",
    r"(scene|scene_plain|area_\d+)/(images|masks)/\d{5}\.\w+",
    r"(scene|scene_plain|area_\d+)/sparse/0/(cameras|images|points3D)\.txt",
    r"outputs/train/(reference|compact|fine|joint|area_\d+)/.+",
    r"pictures_(fine|compact|rooms)/(\d+|view_\d+)\.jpg",
    r"undistorted/((images|sparse|stereo)/.+|run-colmap-\w+\.sh|source\.json)",
    r"(base|depth|finished|start|start_(reference|compact|fine|rooms|\d+))\.npz",
    r"merged\.ply",
)))


def intermediate_files(project_dir: Path) -> list[Path]:
    """The removable files; empty if ``work`` is not a real folder at its place in the project."""
    project = Path(os.path.realpath(project_dir))
    work = project / "products" / "splat" / "work"
    found: list[Path] = []
    if not work.is_dir():
        return found

    def real(path: str) -> bool:  # also False for a junction, which is_symlink() does not see
        return os.path.normcase(os.path.realpath(path)) == os.path.normcase(path)

    if not real(str(work)):
        return found
    for folder, folders, names in os.walk(work):
        folders[:] = [name for name in folders if real(os.path.join(folder, name))]
        for name in names:
            path = Path(folder, name)
            if _OWN.fullmatch(path.relative_to(work).as_posix()) and real(str(path)):
                found.append(path)
    return found


def clear_undistorted(project_dir: Path) -> None:
    """Remove the photos undistorted by an earlier run; raises OSError when something is left that is not ours."""
    products = Path(os.path.realpath(project_dir)) / "products"
    folder = products / "splat" / "work" / "undistorted"
    for path in intermediate_files(project_dir):
        if folder in path.parents:
            remove_generated(path, products)
    if any(not path.is_dir() or path.is_symlink() for path in (folder / "images").rglob("*")):
        raise OSError(f"Files that the splat step did not make are in {folder}")


def clean_work(project_dir: Path, project: dict) -> int:
    """Remove the intermediate files after a successful run; returns the size of the removed files.

    Photos can be hard links: removing them here leaves the other name of the same file as it is."""
    if storage_settings(project.get("settings", {}))["keep_processing_cache"]:
        return 0
    files = intermediate_files(project_dir)
    if not files:
        return 0
    project_dir = Path(os.path.realpath(project_dir))
    work = project_dir / "products" / "splat" / "work"
    # First forget the steps: a step whose files are only partly gone must not count as finished.
    steps = meta.read_json(work / "steps.json") or {}
    meta.write_json(work / "steps.json", {key: value for key, value in steps.items() if key == "masks" or key.startswith("done_")})
    freed = sum(remove_generated(path, project_dir / "products") for path in files)
    for folder in sorted({parent for path in files for parent in path.parents if work in parent.parents}, reverse=True):
        try:
            folder.rmdir()  # children come first; a folder that still holds something stays
        except OSError:
            pass
    return freed
