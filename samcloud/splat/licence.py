# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""May a splat be used commercially? Only when its trainer, the alignment of its cameras and its depths all allow it.

A technical check of the licences of the parts, no legal advice (see docs/splat.md)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from samcloud.splat.meta import read_json, trainer_of
from samcloud.splat.source import depth_model, own_depth

TRAINERS = {"gsplat": ("gsplat", "Apache-2.0", True), "perf_gs": ("PERF-GS", "BSD-3-Clause + Inria", False)}
DEPTHS = {"": ("COLMAP", "BSD-3-Clause", True), "moge2": ("MoGe-2", "MIT", True), "small": ("Depth Anything V2 Small", "Apache-2.0", True),
          "large": ("Depth Anything V2 Large", "CC-BY-NC-4.0", False), "unknown": ("?", "?", False)}


def _part(part: str, name: str, licence: str, commercial: bool | None) -> dict[str, Any]:
    return {"part": part, "name": name, "licence": licence, "commercial": commercial}


def trainer_part(trainer: str) -> dict[str, Any]:
    return _part("trainer", *TRAINERS[trainer])


def _cameras(project_dir: Path) -> dict[str, Any]:
    """``features.json`` is written by the alignment; projects without it were aligned with SiftGPU."""
    products = project_dir / "products"
    made = read_json(products / "sparse" / "features.json")
    if made is None:
        if not (products / "dense" / "sparse").is_dir():
            return _part("cameras", "COLMAP", "", None)  # not aligned yet
        return _part("cameras", "COLMAP + SiftGPU", "SiftGPU: non-commercial", False)
    names = dict.fromkeys(str(made[key]) for key in ("extractor", "matcher") if made.get(key))
    clean = made.get("commercial") is True
    return _part("cameras", " + ".join(names) or "?", "BSD-3-Clause" if clean else "non-commercial", clean)


def licence_status(project_dir: Path | str | None, trainer: str) -> dict[str, Any]:
    """``{"commercial", "parts": [{"part", "name", "licence", "commercial"}]}`` of a splat made now with ``trainer``.

    ``commercial`` is None while that is open: without a project, or before its photos are aligned."""
    parts = [trainer_part(trainer)]
    if project_dir is None:
        parts.append(_part("cameras", "COLMAP", "", None))
    else:
        depth = depth_model(project_dir)
        if own_depth(project_dir, trainer):
            depth = "moge2"  # the run makes its own points instead, see run.make_splat
        parts += [_cameras(Path(project_dir)), _part("depth", *DEPTHS[depth])]
    found = {part["commercial"] for part in parts}
    return {"commercial": False if False in found else None if None in found else True, "parts": parts}


def licence_of(project_dir: Path | str, meta: dict[str, Any]) -> dict[str, Any]:
    """Status of a finished splat, as noted when it was made; older ones were made with PERF-GS."""
    noted = meta.get("licence")
    if isinstance(noted, dict) and noted.get("parts") and isinstance(noted.get("commercial"), bool):
        return noted
    return licence_status(project_dir, trainer_of(meta))
