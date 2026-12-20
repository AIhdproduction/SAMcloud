# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Benchmark shadows: create the two fixed ``*_bench`` projects from the reference projects.

The shadow helper of the class audit (:func:`samcloud.tools.class_audit.shadow.create_shadow`) hard-links the big
read-only inputs and copies the rest; the source project is never written.  This module only adds the benchmark
naming rules and refuses to create anything that is not a ``*_bench`` folder directly below the projects root.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

BENCH_SHADOWS: dict[str, str] = {
    "test_home_v13_tag": "test_home_v13_bench",
    "drohne_v5_industrie_claude_v2": "drohne_v5_industrie_bench",
}

_BENCH_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*_bench$")


def validate_bench_name(name: str) -> str:
    """Return ``name`` when it is a safe ``*_bench`` folder name, else raise ``ValueError``."""
    text = str(name or "").strip()
    if not _BENCH_NAME.fullmatch(text) or text in {".", ".."}:
        raise ValueError(
            f"benchmark shadow names must end with '_bench' and contain no path separators: {name!r}"
        )
    return text


def setup_shadow(
    source: Path | str,
    name: str,
    *,
    ab_root: Path | str,
    log: Callable[[Any], None] = print,
) -> dict[str, Any]:
    """Create one benchmark shadow if missing; returns the shadow info with ``status`` created/present.

    After a successful copy the shadow's cached ``products/dxf/las_info.json`` is retargeted to the
    shadow's own classified cloud (never back into the source).  The retargeted path is reported as
    ``las_info``; a retargeting error is reported as ``las_info_error`` and never fails the creation.
    """
    validate_bench_name(name)
    source = Path(source).resolve()
    ab_root = Path(ab_root).resolve()
    if (ab_root / "project.samcloud.yml").is_file():
        raise ValueError(
            f"refusing to write benchmark shadows inside a project folder: {ab_root}"
        )
    target = (ab_root / name).resolve()
    if target.parent != ab_root:
        raise ValueError(f"refusing to write outside the projects root: {target}")

    def _retarget() -> tuple[str | None, str | None]:
        # imported lazily: measure imports validate_bench_name from this module
        try:
            from samcloud.bench.measure import retarget_bench_las_info

            rewritten = retarget_bench_las_info(target)
        except Exception as error:  # noqa: BLE001 - retargeting must not break creation
            return None, f"{type(error).__name__}: {error}"
        return (str(rewritten) if rewritten is not None else None), None

    def _record_las_info(payload: dict[str, Any]) -> dict[str, Any]:
        las_info, error = _retarget()
        payload["las_info"] = las_info
        if error is not None:
            payload["las_info_error"] = error
        return payload

    if target.exists():
        if (target / "shadow.json").is_file():
            return _record_las_info(
                {"status": "present", "shadow": str(target), "source": str(source)}
            )
        if (target / "_shadow_original_manifest.json").is_file():
            raise ValueError(
                "incomplete benchmark shadow (manifest without shadow.json); "
                f"choose a new name or remove it manually: {target}"
            )
        raise ValueError(
            f"refusing to write into an existing non-bench folder: {target}"
        )
    if not source.is_dir():
        raise FileNotFoundError(f"source project does not exist: {source}")
    from samcloud.tools.class_audit.shadow import create_shadow

    info = create_shadow(source, name, ab_root=ab_root, log=log)
    info = dict(info)
    info["status"] = "created"
    return _record_las_info(info)


def setup_bench_shadows(
    projects_root: Path | str, *, log: Callable[[Any], None] = print
) -> list[dict[str, Any]]:
    """Create every missing benchmark shadow under ``projects_root`` (source never touched)."""
    projects_root = Path(projects_root).resolve()
    results: list[dict[str, Any]] = []
    for source_name, shadow_name in BENCH_SHADOWS.items():
        source = projects_root / source_name
        shadow = projects_root / shadow_name
        if not source.is_dir():
            results.append(
                {
                    "status": "source_missing",
                    "source": str(source),
                    "shadow": str(shadow),
                }
            )
            continue
        try:
            results.append(
                setup_shadow(source, shadow_name, ab_root=projects_root, log=log)
            )
        except Exception as error:  # noqa: BLE001 - report per shadow, keep going
            results.append(
                {
                    "status": "error",
                    "source": str(source),
                    "shadow": str(shadow),
                    "error": f"{type(error).__name__}: {error}",
                }
            )
    return results


__all__ = [
    "BENCH_SHADOWS",
    "setup_bench_shadows",
    "setup_shadow",
    "validate_bench_name",
]
