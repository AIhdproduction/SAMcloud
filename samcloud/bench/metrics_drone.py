# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Drone (outdoor site) point-fit metrics of the benchmark harness.

Reuses the production implementations instead of re-deriving the geometry:

* :mod:`samcloud.assistant.quality.outdoor_fit` (roof fit against the working cloud)
* :func:`samcloud.assistant.review_tools_outdoor._building_fit` (per-building wall / roof RMS, p90, coverage, top)
* the DXF layer counts (buildings, roof parts, windows, fences, curbs, gutters, site walls ...)

Only the ``*_bench`` shadow project is read; all writes happen in ``reports/bench`` of that project.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from samcloud.bench.registry import MetricSpec

LAYER_COUNTS = {
    "buildings": "S-BLDG",
    "roof_parts": "S-BLDG-ROOF",
    "roof_edges": "S-BLDG-ROOF-EDGE",
    "beams": "S-BLDG-BEAM",
    "windows": "S-BLDG-WIND",
    "fences": "S-FENC",
    "curbs": "S-CURB",
    "gutters": "S-GUTR",
    "site_walls": "S-WALL",
    "trees": "S-TREE",
    "shrubs": "S-SHRUB",
    "manholes": "S-MANH",
    "pavements": "S-PAVE",
    "walkways": "S-WALK",
}

# Counts that must not drop by more than 10 % against the reference (guard metrics).
GUARD_COUNT_KEYS = ("windows", "fences", "curbs")

SPECS: dict[str, MetricSpec] = {
    "drone.buildings": MetricSpec("drone.buildings", "higher", 0.0, False, False, "buildings in the scene"),
    "drone.building_fit": MetricSpec(
        "drone.building_fit",
        "higher",
        0.02,
        True,
        False,
        "buildings without a fit reason",
    ),
    "drone.buildings_doubtful": MetricSpec(
        "drone.buildings_doubtful",
        "lower",
        0.0,
        False,
        False,
        "buildings with a fit reason",
    ),
    "drone.building_coverage": MetricSpec(
        "drone.building_coverage",
        "higher",
        0.02,
        False,
        False,
        "mean building point coverage",
    ),
    "drone.wall_rms_m": MetricSpec(
        "drone.wall_rms_m", "lower", 0.02, False, False, "mean building wall RMS (m)"
    ),
    "drone.wall_p90_m": MetricSpec(
        "drone.wall_p90_m", "lower", 0.05, False, False, "mean building wall p90 (m)"
    ),
    "drone.roof_rms_m": MetricSpec(
        "drone.roof_rms_m", "lower", 0.02, False, False, "mean building roof RMS (m)"
    ),
    "drone.roof_p90_m": MetricSpec(
        "drone.roof_p90_m", "lower", 0.05, False, False, "mean building roof p90 (m)"
    ),
    "drone.roof_fit_score": MetricSpec(
        "drone.roof_fit_score", "higher", 0.02, False, False, "outdoor roof fit check"
    ),
    "drone.roof_canopy_m2": MetricSpec(
        "drone.roof_canopy_m2",
        "lower",
        1.0,
        False,
        False,
        "unmodelled canopy area (m2)",
    ),
}
for _key, _layer in LAYER_COUNTS.items():
    _guard = _key in GUARD_COUNT_KEYS
    SPECS[f"dxf.counts.{_key}"] = MetricSpec(
        f"dxf.counts.{_key}",
        "higher",
        0.10 if _guard else 0.0,
        _guard,
        _guard,
        f"DXF layer {_layer}",
    )


def _kind(element: Any) -> str:
    kind = getattr(element, "kind", "")
    return str(getattr(kind, "value", kind))


def find_site_dxf(project: Path | str) -> Path | None:
    """The site DXF of the project; ignores ``last_export.json`` paths outside the project (shadow copies)."""
    project = Path(project)
    export = project / "products" / "dxf" / "export"
    if not export.is_dir():
        return None
    candidates = sorted(
        export.glob("*.dxf"), key=lambda path: path.stat().st_mtime, reverse=True
    )
    if not candidates:
        return None
    recorded: list[str] = []
    try:
        data = json.loads((export / "last_export.json").read_text(encoding="utf-8"))
        recorded = [str(item) for item in data.get("files") or []]
    except (OSError, ValueError, TypeError):
        recorded = []
    local = {path.name: path for path in candidates}
    for text in recorded:
        path = Path(text)
        try:
            inside = path.resolve().is_relative_to(project.resolve())
        except (OSError, ValueError):
            inside = False
        if inside and path.is_file():
            return path
        if path.name in local:
            return local[path.name]
    for path in candidates:
        if path.name.endswith("_Site_clean.dxf"):
            return path
    return candidates[0]


def dxf_counts(path: Path | str) -> dict[str, Any]:
    """Entity counts per DXF layer and the named element counts used by the benchmark."""
    import ezdxf

    document = ezdxf.readfile(str(path))
    layers: Counter[str] = Counter()
    types: Counter[str] = Counter()
    for entity in document.modelspace():
        layers[str(entity.dxf.layer)] += 1
        types[str(entity.dxftype())] += 1
    counts = {key: int(layers.get(layer, 0)) for key, layer in LAYER_COUNTS.items()}
    return {
        "path": str(path),
        "entities": int(sum(types.values())),
        "types": dict(types),
        "layers": dict(sorted(layers.items())),
        "counts": counts,
    }


def scene_counts(scene: Any) -> dict[str, int]:
    """Element counts by kind of the outdoor Scene."""
    counts: Counter[str] = Counter()
    for element in (getattr(scene, "elements", {}) or {}).values():
        counts[_kind(element)] += 1
    return dict(sorted(counts.items()))


def _mean(values: list[float]) -> float | None:
    return round(float(sum(values) / len(values)), 4) if values else None


def building_fit_metrics(cloud: Any, scene: Any) -> dict[str, Any]:
    """Per-building fit of the review tool, aggregated into scalar benchmark metrics."""
    from samcloud.assistant.review_tools_outdoor import _building_fit

    buildings = [
        element
        for element in (getattr(scene, "elements", {}) or {}).values()
        if _kind(element) == "building"
    ]
    rows: list[dict[str, Any]] = []
    for element in buildings:
        try:
            rows.append(_building_fit(cloud, element))
        except Exception as error:  # noqa: BLE001 - one broken building must not fail the benchmark
            rows.append(
                {
                    "id": str(getattr(element, "id", "")),
                    "doubtful": True,
                    "reasons": [f"fit failed: {type(error).__name__}: {error}"],
                }
            )
    doubtful = sum(1 for row in rows if row.get("doubtful"))
    values: dict[str, Any] = {
        "drone.buildings": len(rows),
        "drone.buildings_doubtful": int(doubtful),
        "drone.building_fit": round(1.0 - doubtful / len(rows), 4) if rows else None,
    }
    for key, name in (
        ("wall_rms_m", "drone.wall_rms_m"),
        ("wall_p90_m", "drone.wall_p90_m"),
        ("roof_rms_m", "drone.roof_rms_m"),
        ("roof_p90_m", "drone.roof_p90_m"),
        ("coverage", "drone.building_coverage"),
    ):
        values[name] = _mean(
            [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
        )
    values["buildings"] = rows
    return values


def roof_fit_metrics(ctx: Any) -> dict[str, Any]:
    """Reuse ``outdoor_fit.check_roof_fit`` and expose its score / canopy area as benchmark metrics."""
    from samcloud.assistant.quality import outdoor_fit

    check = outdoor_fit.check_roof_fit(ctx)
    metrics = dict(getattr(check, "metrics", {}) or {})
    return {
        "drone.roof_fit_score": round(float(getattr(check, "score", 0.0)), 4),
        "drone.roof_canopy_m2": metrics.get("canopy_m2"),
        "roof_fit_passed": bool(getattr(check, "passed", False)),
        "roof_fit_details": str(getattr(check, "details", "")),
    }


def drone_context(
    project: Path | str, scene: Any, scene_file: Path | None, cloud: Any
) -> Any:
    """An :class:`OutdoorContext` with the working cloud attached (the quality checks look at ``ctx.cloud``)."""
    from samcloud.assistant.quality.outdoor import OutdoorContext

    ctx = OutdoorContext(
        scene=scene, project=Path(project), scope="site", scene_file=scene_file
    )
    ctx.cloud = cloud  # type: ignore[attr-defined] - the checks read it with getattr(ctx, "cloud", None)
    return ctx


def compute_drone_metrics(
    project: Path | str,
    *,
    scene: Any | None = None,
    cloud: Any | None = None,
    scene_file: Path | None = None,
    dxf_path: Path | None = None,
) -> dict[str, Any]:
    """All drone point-fit + count metrics of one project.  Never raises for a missing single source."""
    project = Path(project)
    notes: list[str] = []
    values: dict[str, Any] = {}
    if scene is None or cloud is None:
        from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud
        from samcloud.assistant.quality.outdoor import load_scene

        if scene is None:
            try:
                scene, scene_file = load_scene(project, "site")
            except Exception as error:  # noqa: BLE001 - report the limitation
                notes.append(f"scene not readable: {type(error).__name__}: {error}")
        if cloud is None:
            try:
                cloud = OutdoorCloud.load(project)
            except Exception as error:  # noqa: BLE001 - report the limitation
                notes.append(
                    f"working cloud not readable: {type(error).__name__}: {error}"
                )
    if dxf_path is None:
        dxf_path = find_site_dxf(project)
    if dxf_path is not None:
        try:
            counts = dxf_counts(dxf_path)
            for key, value in counts["counts"].items():
                values[f"dxf.counts.{key}"] = value
        except Exception as error:  # noqa: BLE001 - a broken DXF must not hide the point fit
            notes.append(f"DXF not readable: {type(error).__name__}: {error}")
    else:
        notes.append("no site DXF found")
    if scene is not None:
        try:
            counts = scene_counts(scene)
            for key, value in counts.items():
                values[f"scene.counts.{key}"] = value
        except Exception as error:  # noqa: BLE001
            notes.append(f"scene counts failed: {type(error).__name__}: {error}")
    if scene is not None and cloud is not None:
        try:
            fit = building_fit_metrics(cloud, scene)
            values.update(
                {
                    key: value
                    for key, value in fit.items()
                    if not isinstance(value, list)
                }
            )
            values["buildings"] = fit.get("buildings") or []
        except Exception as error:  # noqa: BLE001
            notes.append(f"building fit failed: {type(error).__name__}: {error}")
        try:
            ctx = drone_context(project, scene, scene_file, cloud)
            roof = roof_fit_metrics(ctx)
            values.update(
                {
                    key: value
                    for key, value in roof.items()
                    if not isinstance(value, (dict, list))
                }
            )
        except Exception as error:  # noqa: BLE001
            notes.append(f"roof fit failed: {type(error).__name__}: {error}")
    return {
        "metrics": numeric(values),
        "details": values,
        "notes": notes,
        "dxf_path": None if dxf_path is None else str(dxf_path),
    }


def numeric(values: dict[str, Any]) -> dict[str, float]:
    result: dict[str, float] = {}
    for key, value in values.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            number = float(value)
            if math.isfinite(number):
                result[str(key)] = number
    return result


__all__ = [
    "GUARD_COUNT_KEYS",
    "LAYER_COUNTS",
    "SPECS",
    "building_fit_metrics",
    "compute_drone_metrics",
    "drone_context",
    "dxf_counts",
    "find_site_dxf",
    "numeric",
    "roof_fit_metrics",
    "scene_counts",
]
