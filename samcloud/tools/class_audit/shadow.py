# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Throwaway shadow copies of a project for ``pipeline.py --refine-from-cache`` / ``--reclassify`` A/B runs.

What the pipeline touches (read from samcloud/engine/pipeline.py and processing_cache.py):

* ``--refine-from-cache`` copies ``processing_cache/classified_after_sam.ply`` (+ scores, instances_source) into
  ``products/classified`` and runs step 6 **directly on processing_cache/dense** with ``keep_caches=True``:
  it reads stereo/depth_maps + normal_maps, images, sparse, sam_labels, sam_mirror, depth_prior and writes the
  step-6 JSON reports next to them (surface_fusion.json, depth_fill.json, ...). Depth priors are recomputed
  (``np.save`` into ``dense/depth_prior``) when the cached ones are missing; plane/point-cleaning helpers can
  rewrite ``fused.ply`` / ``fused.ply.vis`` in place. Products, reports and products/depth are rewritten.
* ``--reclassify`` stages ``processing_cache/dense`` into ``reclassify_staging_<uuid>/dense`` (hard links) when
  ``products/dense/fused.ply`` is absent, writes new sam_labels/sam_mirror there and marks the cache
  ``reclassified.json``.

Therefore everything is **copied** except inputs that no step ever opens for writing, which are **hard-linked**:
``processing_cache/dense/stereo/**`` (depth and normal maps), ``processing_cache/dense/images/**``, ``inputs/**``
and ``products/database.db.gz``. Deleting or replacing a hard link never alters the original; only an in-place
write would, and none of those files is written in place by step 6 or the reclassification.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from .common import REPO_ROOT, Timer, write_json

AB_ROOT = REPO_ROOT / "projects" / "_ab"
MANIFEST_TREES = ("processing_cache", "products")
LINK_PREFIXES = (
    ("processing_cache", "dense", "stereo"),
    ("processing_cache", "dense", "images"),
    ("inputs",),
    ("products", "database.db.gz"),
)
SKIP_TOP = {"colmap"}            # SfM workspace: never read by refine/reclassify
SKIP_PARTS = {"__pycache__"}


def build_manifest(project: Path, trees=MANIFEST_TREES) -> dict:
    """path -> [size, mtime_ns] for every file below ``trees`` of ``project``."""
    project = Path(project)
    files = {}
    for tree in trees:
        base = project / tree
        if not base.exists():
            continue
        for root, _dirs, names in os.walk(base):
            for name in names:
                path = Path(root) / name
                try:
                    stat = path.stat()
                except OSError:
                    continue
                files[path.relative_to(project).as_posix()] = [stat.st_size, stat.st_mtime_ns]
    return {"project": str(project), "created_at": datetime.now(timezone.utc).isoformat(), "trees": list(trees),
            "files": files}


def check_manifest(project: Path, manifest: dict) -> dict:
    """Compare the current state of ``project`` against a manifest; ``ok`` only when nothing changed."""
    current = build_manifest(project, manifest.get("trees", MANIFEST_TREES))["files"]
    before = manifest["files"]
    missing = sorted(set(before) - set(current))
    added = sorted(set(current) - set(before))
    changed = sorted(path for path in set(before) & set(current) if before[path] != current[path])
    return {"ok": not (missing or added or changed), "files": len(before), "missing": missing, "added": added,
            "changed": changed}


def _should_link(relative: Path) -> bool:
    parts = relative.parts
    return any(parts[:len(prefix)] == prefix for prefix in LINK_PREFIXES)


def create_shadow(project: Path, name: str, *, ab_root: Path = AB_ROOT, log=print) -> dict:
    project = Path(project).resolve()
    if not (project / "processing_cache").is_dir() and not (project / "products").is_dir():
        raise ValueError(f"{project} is not a project folder")
    ab_root = Path(ab_root).resolve()
    shadow = ab_root / name
    if shadow.exists():
        raise FileExistsError(f"Shadow {shadow} exists already; choose another name (shadows are never overwritten)")
    if shadow == project or project in shadow.parents:
        raise ValueError("A shadow must not live inside its source project")
    with Timer() as timer:
        manifest = build_manifest(project)
        shadow.mkdir(parents=True)
        write_json(shadow / "_shadow_original_manifest.json", manifest)
        linked = copied = link_failed = 0
        linked_bytes = copied_bytes = 0
        for root, dirs, names in os.walk(project):
            root_path = Path(root)
            relative_root = root_path.relative_to(project)
            if relative_root.parts and (relative_root.parts[0] in SKIP_TOP or SKIP_PARTS & set(relative_root.parts)):
                dirs[:] = []
                continue
            if not relative_root.parts:
                dirs[:] = [d for d in dirs if d not in SKIP_TOP and not d.startswith("reclassify_staging_")]
            for file_name in names:
                source = root_path / file_name
                relative = relative_root / file_name
                target = shadow / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                size = source.stat().st_size
                if _should_link(relative):
                    try:
                        os.link(source, target)
                        linked += 1
                        linked_bytes += size
                        continue
                    except OSError:
                        link_failed += 1
                shutil.copy2(source, target)
                copied += 1
                copied_bytes += size
    info = {
        "shadow": str(shadow), "source": str(project), "created_at": datetime.now(timezone.utc).isoformat(),
        "linked_files": linked, "linked_gb": round(linked_bytes / 1024 ** 3, 3),
        "copied_files": copied, "copied_gb": round(copied_bytes / 1024 ** 3, 3), "link_failed": link_failed,
        "seconds": round(timer.seconds, 1), "manifest": str(shadow / "_shadow_original_manifest.json"),
        "hard_linked": ["/".join(prefix) for prefix in LINK_PREFIXES],
        "skipped": sorted(SKIP_TOP),
        "commands": shadow_commands(shadow),
        "check": f"python -m samcloud.tools.class_audit shadow-check \"{project}\" "
                 f"\"{shadow / '_shadow_original_manifest.json'}\"",
    }
    write_json(shadow / "shadow.json", info)
    log(json.dumps({k: v for k, v in info.items() if k != "commands"}, indent=2))
    return info


def shadow_commands(shadow: Path) -> dict:
    """Pipeline command lines for the shadow, built with the app's own command builder."""
    try:
        import yaml

        from samcloud.app.processing import ProcessingManager

        project = yaml.safe_load((shadow / "project.samcloud.yml").read_text(encoding="utf-8"))
        base = ProcessingManager._pipeline_command(None, shadow, project, "none")  # noqa: SLF001 - pure builder
        base = [sys.executable if part == sys.executable else str(part) for part in base]
        return {"refine_from_cache": [*base, "--refine-from-cache"], "reclassify": [*base, "--reclassify"]}
    except Exception as error:  # noqa: BLE001 - informative only
        return {"error": f"could not build pipeline command: {error}"}
