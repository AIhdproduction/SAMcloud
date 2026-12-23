# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Measure one benchmark shadow and write its comparable report + ledger record.

``--mode measure`` never regenerates, ``--mode scripts`` runs the no-AI export first,
``--mode ai`` the same with the AI review enabled (provider/model from the project override).
Indoor projects use ``samcloud.engine.auto_dxf``; drone projects whose environment cache is
complete use the dedicated ``samcloud.bench.drone_cad`` path (the ``drone_outdoor``/``cad_snap``
chain) instead.  Only ``*_bench`` projects are written; the source projects are read-only.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import yaml

from samcloud.bench import (  # noqa: F401 - importing registers the metric groups
    metrics_cleanliness,
    metrics_completeness,
    metrics_drone,
    metrics_gt,
    metrics_indoor,
    metrics_realism,
    metrics_wall_sharpness,
)
from samcloud.bench.drone_cad import DRONE_STEPS, RESULT_PREFIX
from samcloud.bench.registry import MetricSpec, collect_metrics
from samcloud.bench.settings import load_bench_settings
from samcloud.bench.setup import validate_bench_name

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEVANT_CONFIGS = (
    "config/ai_assistant.yaml",
    "config/bim_export.yaml",
    "config/bim_openings.yaml",
    "config/bim_scene.yaml",
    "config/cad_snap.yml",
    "config/classes.json",
    "config/drone_outdoor.yaml",
    "config/dxf_export.yaml",
    "config/dxf_layers.yaml",
    "config/geometry.yml",
    "config/ortho_plan.yaml",
)
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
MODES = ("measure", "scripts", "ai")

ELEMENT_SPEC = MetricSpec(
    "element", "higher", 0.0, False, False, "indoor element count"
)
BASE_SPECS: dict[str, MetricSpec] = {
    # P1c: the two headline values are the gate; the total is kept for comparison with older reports
    "scorecard_total": MetricSpec(
        "scorecard_total", "higher", 0.5, False, False, "scorecard total (0..100)"
    ),
    "scorecard_realism": MetricSpec(
        "scorecard_realism",
        "higher",
        0.5,
        True,
        False,
        "scorecard realism: point cloud + photos (0..100)",
    ),
    "scorecard_hygiene": MetricSpec(
        "scorecard_hygiene",
        "higher",
        0.5,
        True,
        False,
        "scorecard hygiene: formal checks (0..100)",
    ),
    "measure_seconds": MetricSpec(
        "measure_seconds", "lower", 5.0, False, False, "measurement seconds"
    ),
    "run_seconds": MetricSpec(
        "run_seconds", "lower", 5.0, False, False, "total seconds"
    ),
}


def project_dir(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        candidate = Path.cwd() / path
        if candidate.is_dir():
            path = candidate
        else:
            path = REPO_ROOT / "projects" / path
    return Path(path).resolve()


def bench_ledger_path(repo_root: Path | str = REPO_ROOT) -> Path:
    return Path(repo_root) / "reports" / "bench" / "ledger.jsonl"


def append_ledger(path: Path | str, record: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def parse_set_expression(expr: str) -> tuple[list[str], object]:
    """Split ``section.key=value`` into a dotted path and a YAML-parsed value.

    Each path component is stripped of surrounding whitespace (an empty component is rejected).  An
    empty raw value (``KEY=``) means ``None``.  Otherwise the raw value is kept as a string when it
    is not valid YAML or when YAML maps it to ``None`` for anything other than an explicit ``null``.
    """
    key, separator, raw = str(expr).partition("=")
    if not separator:
        raise ValueError(f"--set expects KEY=VALUE (dotted path): {expr!r}")
    path = [part.strip() for part in key.split(".")]
    if not key.strip() or any(not part for part in path):
        raise ValueError(f"--set has an empty section/key: {expr!r}")
    if not raw.strip():
        value: object = None
    else:
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError:
            value = raw
        if value is None and raw.strip().lower() != "null":
            value = raw
    return path, value


def build_overlay_from_sets(sets: Iterable[str]) -> dict[str, Any]:
    """Build a nested overlay mapping from ``section.key=value`` expressions.

    A path used both as a scalar and as a mapping raises ``ValueError``.
    """
    overlay: dict[str, Any] = {}
    for expr in sets or ():
        path, value = parse_set_expression(expr)
        cursor = overlay
        for index, part in enumerate(path):
            qualified = ".".join(path[: index + 1])
            if index == len(path) - 1:
                if isinstance(cursor.get(part), dict):
                    raise ValueError(
                        f"conflicting --set {expr!r}: {qualified} is already a mapping"
                    )
                cursor[part] = value
            else:
                existing = cursor.get(part)
                if existing is None and part not in cursor:
                    cursor[part] = {}
                    existing = cursor[part]
                if not isinstance(existing, dict):
                    raise ValueError(
                        f"conflicting --set {expr!r}: {qualified} is already a scalar value"
                    )
                cursor = existing
    return overlay


def prepare_overlay(
    overlay_path: Path | str | None = None, sets: Iterable[str] = ()
) -> dict[str, Any] | None:
    """Create the effective overlay for a benchmark run, or ``None`` when no overlay was requested.

    ``--set`` expressions are merged over the base ``--overlay`` file (when given) and written to a
    temporary YAML file outside the repository; the subprocess inherits it through
    ``SAMCLOUD_CONFIG_OVERLAY``.  Without ``--set`` the given overlay file is used unchanged.
    """
    set_list = [str(expr) for expr in (sets or ())]
    if overlay_path is None and not set_list:
        return None
    built = build_overlay_from_sets(set_list)
    base: dict[str, Any] = {}
    if overlay_path is not None:
        base_path = Path(overlay_path)
        if not base_path.is_file():
            raise FileNotFoundError(f"overlay file does not exist: {base_path}")
        from samcloud.core.configuration import load_yaml

        base = load_yaml(base_path)
    if not set_list:
        assert overlay_path is not None
        return {
            "path": str(Path(overlay_path).resolve()),
            "content": base,
            "sets": [],
            "generated": False,
        }
    from samcloud.core.configuration import deep_merge

    content = deep_merge(base, built)
    try:
        json.dumps(content)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"overlay content is not JSON-serialisable: {error}"
        ) from error
    directory = Path(tempfile.mkdtemp(prefix="samcloud_bench_overlay_"))
    target = directory / "overlay.yml"
    target.write_text(
        yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return {
        "path": str(target.resolve()),
        "content": content,
        "sets": set_list,
        "generated": True,
    }


def retarget_bench_las_info(project: Path | str) -> Path | None:
    """Point a bench project's cached ``las_info.json`` at its own classified cloud, if needed.

    Only ``*_bench`` projects are touched, and both the classified cloud and the ``las_info.json``
    must resolve inside the (resolved) bench project; otherwise nothing is written and ``None`` is
    returned.  This prevents symlink/junction escapes back into the source project.
    """
    raw_project = Path(project)
    project = raw_project.resolve()
    if not project.name.endswith("_bench"):
        return None
    classified = raw_project / "products" / "classified"
    cloud = classified / "classified.ply"
    if not cloud.is_file():
        cloud = classified / "classified.las"
        if not cloud.is_file():
            return None
    info_path = raw_project / "products" / "dxf" / "las_info.json"
    if not info_path.is_file():
        return None
    target = cloud.resolve()
    if not target.is_relative_to(project) or not info_path.resolve().is_relative_to(
        project
    ):
        return None
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict):
        return None
    recorded = info.get("las_path")
    if recorded is not None:
        recorded_path = Path(str(recorded))
        if not recorded_path.is_absolute():
            recorded_path = project / recorded_path
        try:
            if recorded_path.resolve() == target:
                return None
        except OSError:
            pass
    info["las_path"] = str(target)
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=str(info_path.parent),
        prefix=info_path.name + ".",
        suffix=".tmp",
        delete=False,
    )
    try:
        json.dump(info, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.close()
        os.replace(handle.name, info_path)
    except BaseException:
        handle.close()
        try:
            os.unlink(handle.name)
        except OSError:
            pass
        raise
    return info_path


def report_path(project: Path | str, label: str) -> Path:
    if not _LABEL.fullmatch(str(label or "")):
        raise ValueError(f"invalid benchmark label: {label!r}")
    return Path(project) / "reports" / "bench" / f"{label}.json"


def write_report(project: Path | str, label: str, payload: dict[str, Any]) -> Path:
    path = report_path(project, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


# ------------------------------------------------------------------------------------------- stable frame offset
#
# The classified cloud is rotated into the plan frame but not translated.  Re-estimating that translation on every
# run made the indoor wall metrics depend on a few centimetres of fit noise (P0.9d).  A bench project therefore stores
# one translation in ``reports/bench/frame_offset.json`` and reuses it on every later measurement.  Whenever the plan
# frame (origin/rotation/scale) is known, the exact transform is preferred over a fresh nearest-point estimate; the
# estimate is only a fallback for legacy plans without frame metadata.

FRAME_OFFSET_SCHEMA = 1
_COUNT_KEYS = (
    "walls_total",
    "openings_total",
    "rooms_total",
    "furniture_count",
    "ceiling_objects_count",
)


def frame_offset_path(project: Path | str) -> Path:
    """``reports/bench/frame_offset.json`` of a bench project."""
    return Path(project) / "reports" / "bench" / "frame_offset.json"


def load_frame_offset(project: Path | str) -> dict[str, Any] | None:
    """The stored frame offset record, or ``None`` when missing/unreadable/invalid."""
    path = frame_offset_path(project)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return None
        recorded_project = payload.get("project")
        if recorded_project is not None and str(recorded_project) != Path(project).name:
            return None
        raw = payload.get("offset")
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            return None
        offset = [float(value) for value in raw]
        if not all(math.isfinite(value) for value in offset):
            return None
    except (OSError, ValueError, TypeError):
        return None
    payload["offset"] = offset
    payload["path"] = str(path)
    return payload


def _write_text_atomic(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        dir=str(path.parent),
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    )
    try:
        handle.write(text)
        handle.flush()
        handle.close()
        os.replace(handle.name, path)
    except BaseException:
        handle.close()
        try:
            os.unlink(handle.name)
        except OSError:
            pass
        raise
    return path


def write_frame_offset(project: Path | str, payload: dict[str, Any]) -> Path:
    """Store one frame offset record atomically."""
    return _write_text_atomic(
        frame_offset_path(project),
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def _frame_summary(plan: Any) -> dict[str, Any] | None:
    frame = plan.get("frame") if isinstance(plan, dict) else None
    if not isinstance(frame, dict):
        return None
    summary = {
        key: frame[key]
        for key in ("origin", "rotation", "scale_factor", "scale")
        if key in frame
    }
    return summary or None


def _frames_equal(left: Any, right: Any, tolerance: float = 1e-6) -> bool:
    """Whether two recorded plan frames describe the same transform."""
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    try:
        left_origin = np.asarray(left.get("origin"), dtype=float)
        right_origin = np.asarray(right.get("origin"), dtype=float)
        left_rotation = np.asarray(left.get("rotation"), dtype=float)
        right_rotation = np.asarray(right.get("rotation"), dtype=float)
        left_scale = float(left.get("scale_factor", left.get("scale", 1.0)))
        right_scale = float(right.get("scale_factor", right.get("scale", 1.0)))
    except (TypeError, ValueError):
        return False
    if left_origin.shape != (3,) or right_origin.shape != (3,):
        return False
    if left_rotation.shape != (3, 3) or right_rotation.shape != (3, 3):
        return False
    return bool(
        np.allclose(left_origin, right_origin, atol=tolerance)
        and np.allclose(left_rotation, right_rotation, atol=tolerance)
        and math.isclose(left_scale, right_scale, rel_tol=0.0, abs_tol=tolerance)
    )


def _wall_points_2d(points: Any, classes: Any) -> np.ndarray:
    """XY of the wall-class points in the same z band the indoor metrics use."""
    array = np.asarray(points, dtype=float)
    cls = np.asarray(classes).reshape(-1)
    if array.ndim != 2 or len(array) != len(cls) or array.shape[1] < 2:
        return np.zeros((0, 2), dtype=float)
    mask = cls == metrics_indoor.WALL_CLASS
    if array.shape[1] >= 3:
        mask = (
            mask
            & (array[:, 2] > metrics_indoor.WALL_Z[0])
            & (array[:, 2] < metrics_indoor.WALL_Z[1])
        )
    return array[mask][:, :2]


def resolve_frame_offset(
    project: Path | str,
    *,
    plan: Any = None,
    wall_points: Any = None,
    refit_offset: bool = False,
    write: bool = True,
    applied_rotation: Any = None,
) -> dict[str, Any]:
    """Return the project's stable cloud-to-plan offset, creating it only when absent or ``refit_offset``.

    The exact transform of the plan frame wins over the nearest-point estimate.  A stored file is reused verbatim
    (``refit_offset=False``) so later ``measure``/``scripts`` runs see the same translation as the first run.
    """
    path = frame_offset_path(project)
    existing = load_frame_offset(project)
    if existing is not None and not refit_offset:
        record = dict(existing)
        current_frame = _frame_summary(plan)
        if current_frame is not None and isinstance(record.get("frame"), dict):
            record["frame_matches_current"] = _frames_equal(
                record["frame"], current_frame
            )
        return record
    exact = metrics_indoor.offset_from_plan_frame(
        plan or {}, applied_rotation=applied_rotation
    )
    if exact is not None:
        source = "frame"
        offset = exact
    else:
        walls = list(plan.get("walls") or []) if isinstance(plan, dict) else []
        points = (
            np.zeros((0, 2), dtype=float)
            if wall_points is None
            else np.asarray(wall_points, dtype=float)
        )
        offset = metrics_indoor.estimate_offset(walls, points)
        source = "estimated"
    record: dict[str, Any] = {
        "schema_version": FRAME_OFFSET_SCHEMA,
        "project": Path(project).name,
        "kind": "indoor",
        "source": source,
        "offset": [float(offset[0]), float(offset[1])],
        "created": datetime.now(timezone.utc).isoformat(),
        "refit": bool(refit_offset),
        "frame": _frame_summary(plan),
        "path": str(path),
    }
    if write:
        write_frame_offset(project, record)
    return record


def label_snapshot_dir(project: Path | str, label: str) -> Path:
    """``reports/bench/snapshots/<label>/`` with the plan output a later ``--remeasure`` can replay."""
    if not _LABEL.fullmatch(str(label or "")):
        raise ValueError(f"invalid benchmark label: {label!r}")
    return Path(project) / "reports" / "bench" / "snapshots" / str(label)


def _plan_json(plan: dict[str, Any]) -> str:
    """Canonical serialisation shared by the snapshot writer and the plan fingerprint."""
    return json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _plan_sha256(plan: dict[str, Any]) -> str:
    return hashlib.sha256(_plan_json(plan).encode("utf-8")).hexdigest()


def write_label_snapshot(
    project: Path | str, label: str, plan: dict[str, Any], level: str | None
) -> Path:
    """Persist the plan model of one indoor label (small JSON; the cloud itself is shared and stays in place)."""
    directory = label_snapshot_dir(project, label)
    directory.mkdir(parents=True, exist_ok=True)
    data = _plan_json(plan)
    plan_path = directory / "plan_model.json"
    _write_text_atomic(plan_path, data)
    meta = {
        "schema_version": 1,
        "project": Path(project).name,
        "label": str(label),
        "level": level,
        "when": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": hashlib.sha256(data.encode("utf-8")).hexdigest(),
        "plan_path": str(plan_path),
    }
    _write_text_atomic(
        directory / "meta.json",
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    return plan_path


def load_label_snapshot(
    project: Path | str, label: str
) -> tuple[dict[str, Any], str | None, dict[str, Any]] | None:
    """The stored plan model + level + metadata of a label, or ``None``.

    The plan is read independently of ``meta.json``; when the metadata carries a ``plan_sha256`` the stored file must
    still match it (a truncated/edited snapshot is treated as unavailable).
    """
    directory = label_snapshot_dir(project, label)
    plan_path = directory / "plan_model.json"
    if not plan_path.is_file():
        return None
    try:
        raw = plan_path.read_bytes()
        plan = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(plan, dict):
        return None
    meta_path = directory / "meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, ValueError, TypeError):
            meta = {}
    recorded_hash = meta.get("plan_sha256")
    if recorded_hash is not None and recorded_hash != _plan_sha256(plan):
        return None
    return plan, meta.get("level"), meta


def _plan_matches_report(plan: dict[str, Any], report: dict[str, Any]) -> bool:
    """Whether the current plan output is plausibly the one a stored report was measured from."""
    if not isinstance(report, dict):
        return False
    details = report.get("details")
    if not isinstance(details, dict):
        details = {}
    recorded_hash = details.get("plan_sha256")
    if recorded_hash is not None:
        return recorded_hash == _plan_sha256(plan)
    expected = report.get("element_counts")
    if not isinstance(expected, dict) or not expected:
        return False
    try:
        current = metrics_indoor.element_counts(plan)
    except Exception:  # noqa: BLE001 - an unreadable plan cannot be matched
        return False
    compared = 0
    for key in _COUNT_KEYS:
        if key not in expected:
            continue
        compared += 1
        expected_value = expected[key]
        if expected_value is None:
            return False
        try:
            if int(current.get(key, -1)) != int(expected_value):
                return False
        except (TypeError, ValueError):
            return False
    if compared == 0:
        return False
    for key in ("wall_length_m", "exterior_wall_length_m", "rooms_area_m2"):
        if key not in expected or key not in current:
            continue
        try:
            if abs(float(current[key]) - float(expected[key])) > 0.05:
                return False
        except (TypeError, ValueError):
            return False
    expected_walls = [
        (str(row.get("id") or ""), str(row.get("kind") or ""))
        for row in details.get("per_wall") or []
    ]
    current_walls = [
        (str(wall.get("id") or ""), str(wall.get("kind") or ""))
        for wall in plan.get("walls") or []
    ]
    if expected_walls and current_walls and expected_walls != current_walls:
        return False
    return True


def remeasure_labels(
    project: Path | str,
    labels: Iterable[str],
    *,
    write: bool = True,
    refit_offset: bool = False,
    repo_root: Path | str = REPO_ROOT,
) -> list[dict[str, Any]]:
    """Re-measure stored indoor labels with the project's fixed offset.

    Reads ``reports/bench/snapshots/<label>/plan_model.json`` when present.  Older labels without a snapshot are only
    re-measured when the current plan output still matches the stored report's element counts and wall ids; otherwise
    the label is skipped with the reason (its output was overwritten by a later run).
    """
    project = project_dir(project)
    if write and not project.name.endswith("_bench"):
        raise ValueError(
            f"refusing to write benchmark reports into a non-bench project: {project.name}"
        )
    if write:
        validate_bench_name(project.name)
    points: np.ndarray | None = None
    classes: np.ndarray | None = None
    results: list[dict[str, Any]] = []
    for raw_label in labels:
        label = str(raw_label)
        result: dict[str, Any] = {"label": label}
        try:
            report_file = report_path(project, label)
        except ValueError as error:
            result.update(status="skipped", reason=f"invalid label: {error}")
            results.append(result)
            continue
        if not report_file.is_file():
            result.update(status="skipped", reason=f"no stored report at {report_file}")
            results.append(result)
            continue
        try:
            original = json.loads(report_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            result.update(status="skipped", reason=f"stored report unreadable: {error}")
            results.append(result)
            continue
        if not isinstance(original, dict):
            result.update(status="skipped", reason="stored report is not a JSON object")
            results.append(result)
            continue
        kind = original.get("kind") or project_kind(project)
        if kind != "indoor":
            result.update(
                status="skipped",
                reason=f"label kind {kind!r} has no indoor frame offset",
            )
            results.append(result)
            continue
        snapshot = load_label_snapshot(project, label)
        if snapshot is not None:
            plan, level, _meta = snapshot
            output_source = f"snapshot:{label_snapshot_dir(project, label)}"
        else:
            try:
                plan, level = metrics_indoor.load_indoor_plan(project)
            except Exception as error:  # noqa: BLE001 - a skipped label is not a failed run
                result.update(
                    status="skipped",
                    reason=(
                        "no stored snapshot and no current plan outputs: "
                        f"{type(error).__name__}: {error}"
                    ),
                )
                results.append(result)
                continue
            if not _plan_matches_report(plan, original):
                result.update(
                    status="skipped",
                    reason=(
                        "no stored snapshot and the current plan outputs do not match this label"
                    ),
                )
                results.append(result)
                continue
            output_source = (
                "current products/dxf plan output (matched the stored report)"
            )
        if points is None or classes is None:
            points, classes = metrics_indoor.load_classified_points(project)
        offset_record = resolve_frame_offset(
            project,
            plan=plan,
            wall_points=_wall_points_2d(points, classes),
            refit_offset=refit_offset,
            write=write,
            applied_rotation=metrics_indoor.load_alignment_rotation(project),
        )
        offset = tuple(offset_record["offset"])
        try:
            computed = metrics_indoor.compute_indoor_metrics(
                plan, points, classes, offset=offset
            )
        except Exception as error:  # noqa: BLE001 - report per label
            result.update(
                status="error",
                reason=f"re-measure failed: {type(error).__name__}: {error}",
            )
            results.append(result)
            continue
        values = metrics_indoor.numeric(computed)
        specs = {
            key: metrics_indoor.SPECS[key].to_dict()
            for key in values
            if key in metrics_indoor.SPECS
        }
        payload: dict[str, Any] = {
            "schema_version": 1,
            "label": f"{label}.remeasured",
            "source_label": label,
            "project": project.name,
            "project_path": str(project),
            "kind": "indoor",
            "mode": "remeasure",
            "when": datetime.now(timezone.utc).isoformat(),
            "output_source": output_source,
            "frame_offset": offset_record,
            "metrics": values,
            "metric_specs": specs,
            "element_counts": metrics_indoor.element_counts(plan),
            "details": {
                "level": level,
                "offset": list(offset),
                "plan_sha256": _plan_sha256(plan),
                "per_wall": computed.get("per_wall"),
                "furniture_items": computed.get("furniture_items"),
                "kitchen_items": computed.get("kitchen_items"),
            },
            "notes": (
                [
                    "stored frame_offset was created for a different plan frame; "
                    "run --refit-offset to recompute"
                ]
                if offset_record.get("frame_matches_current") is False
                else []
            ),
        }
        if write:
            payload["report"] = str(
                write_report(project, f"{label}.remeasured", payload)
            )
        result.update(
            status="measured",
            metrics=values,
            frame_offset=offset_record,
            output_source=output_source,
            report=payload.get("report"),
        )
        results.append(result)
    return results


def project_kind(project: Path | str) -> str:
    project = Path(project)
    try:
        from samcloud.core.configuration import load_yaml

        data = load_yaml(project / "project.samcloud.yml")
        class_set = (
            (data.get("settings") or {}).get("classification", {}).get("class_set")
        )
        if class_set == "indoor":
            return "indoor"
        if class_set == "outdoor":
            return "drone"
    except Exception:  # noqa: BLE001 - fall back to the directory layout
        pass
    if any((project / "products" / "dxf").glob("level_*")):
        return "indoor"
    if (project / "products" / "environment").is_dir():
        return "drone"
    raise ValueError(f"cannot determine the project kind of {project}")


#: Environment checkpoints that must already exist before the drone CAD path is worth running.  ``buildings``
#: is intentionally absent (it is a re-run step) and so are ``scene``/``qa`` (rebuilt from these).
_ENVIRONMENT_CAD_CHECKPOINTS = (
    "load.pkl",
    "semantics.pkl",
    "terrain.pkl",
    "vegetation.pkl",
    "pavement.pkl",
    "tin.pkl",
    "site.pkl",
)


def uses_environment_cad(project: Path | str) -> bool:
    """Whether regeneration for this project should use the drone environment CAD path.

    True only for drone-kind projects that already have ``products/environment/state.json`` and the cache
    checkpoints the CAD-only steps build on.  Missing/unreadable inputs return False (never raise), so drone
    projects without environment caches stay on ``samcloud.engine.auto_dxf``.
    """
    try:
        if project_kind(project) != "drone":
            return False
        environment = Path(project) / "products" / "environment"
        if not (environment / "state.json").is_file():
            return False
        cache = environment / "cache"
        return all((cache / name).is_file() for name in _ENVIRONMENT_CAD_CHECKPOINTS)
    except Exception:  # noqa: BLE001 - an unreadable project is not a drone CAD candidate
        return False


def git_state(repo_root: Path | str = REPO_ROOT) -> dict[str, Any]:
    result: dict[str, Any] = {"head": None, "dirty_count": None, "error": None}
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=15,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        result["head"] = head.stdout.strip() if head.returncode == 0 else None
        result["dirty_count"] = len(
            [line for line in status.stdout.splitlines() if line.strip()]
        )
        if head.returncode != 0 or status.returncode != 0:
            result["error"] = (head.stderr or status.stderr or "").strip()[:300]
    except Exception as error:  # noqa: BLE001 - code state is informative
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def config_hashes(repo_root: Path | str = REPO_ROOT) -> dict[str, Any]:
    repo_root = Path(repo_root)
    files: dict[str, str] = {}
    combined = hashlib.sha256()
    for relative in RELEVANT_CONFIGS:
        path = repo_root / relative
        if not path.is_file():
            continue
        data = path.read_bytes()
        files[relative] = hashlib.sha256(data).hexdigest()[:16]
        combined.update(relative.encode("utf-8") + b"\0" + data)
    return {"files": files, "combined": combined.hexdigest()[:16] if files else None}


def build_auto_dxf_command(
    project: Path | str,
    mode: str,
    *,
    python: str | None = None,
    project_override: Any = None,
) -> list[str]:
    if mode not in ("scripts", "ai"):
        raise ValueError(f"regeneration mode must be scripts or ai, not {mode!r}")
    command = [
        python or sys.executable,
        "-m",
        "samcloud.engine.auto_dxf",
        "--project",
        str(project),
        "--ai-review",
        "0" if mode == "scripts" else "1",
    ]
    if mode == "ai":
        override = (
            project_override
            if project_override is not None
            else _project_override(project)
        )
        from samcloud.bench.settings import fixed_benchmark_model

        provider, model = fixed_benchmark_model(override.get("provider"), override.get("model"), project)
        if provider:
            command += ["--ai-provider", provider]
        if model is not None:
            command += ["--ai-model", model]
    return command


def build_drone_cad_command(
    project: Path | str,
    mode: str,
    *,
    python: str | None = None,
    project_override: Any = None,
    steps: str | list[str] | tuple[str, ...] = DRONE_STEPS,
) -> list[str]:
    """Command for the drone environment CAD path (used when :func:`uses_environment_cad` is true)."""
    if mode not in ("scripts", "ai"):
        raise ValueError(f"regeneration mode must be scripts or ai, not {mode!r}")
    step_text = (
        ",".join(map(str, steps)) if isinstance(steps, (list, tuple)) else str(steps)
    )
    command = [
        python or sys.executable,
        "-m",
        "samcloud.bench.drone_cad",
        "--project",
        str(project),
        "--steps",
        step_text,
    ]
    if mode == "scripts":
        command += ["--cad-only", "--ai-review", "0"]
    else:
        command += ["--ai-review", "1"]
        override = (
            project_override
            if project_override is not None
            else _project_override(project)
        )
        from samcloud.bench.settings import fixed_benchmark_model

        provider, model = fixed_benchmark_model(override.get("provider"), override.get("model"), project)
        if provider:
            command += ["--ai-provider", provider]
        if model is not None:
            command += ["--ai-model", model]
    return command


def _project_override(project: Path | str) -> dict[str, Any]:
    try:
        from samcloud.dxf.ai_review import project_override

        return dict(project_override(project))
    except Exception:  # noqa: BLE001 - no project override available
        return {}


def regenerate(
    project: Path | str,
    mode: str,
    *,
    repo_root: Path | str = REPO_ROOT,
    overlay: Path | str | None = None,
) -> dict[str, Any]:
    retarget_bench_las_info(project)
    env = os.environ.copy()
    # Leave an inherited ambient overlay untouched when no explicit one was given, so the child
    # sees the same config the parent measurement recorded.
    if overlay is not None:
        env["SAMCLOUD_CONFIG_OVERLAY"] = str(overlay)
    if uses_environment_cad(project):
        return _regenerate_environment(project, mode, repo_root=repo_root, env=env)
    command = build_auto_dxf_command(project, mode)
    started = time.perf_counter()
    process = subprocess.run(
        command,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        errors="replace",
        env=env,
    )
    record: dict[str, Any] = {
        "command": command,
        "returncode": int(process.returncode),
        "seconds": round(time.perf_counter() - started, 1),
        "stdout_tail": (process.stdout or "")[-2000:],
        "stderr_tail": (process.stderr or "")[-2000:],
    }
    try:
        record["auto_dxf"] = json.loads(
            (Path(project) / "reports" / "auto_dxf.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        record["auto_dxf"] = None
    return record


def _regenerate_environment(
    project: Path | str,
    mode: str,
    *,
    repo_root: Path | str,
    env: dict[str, str],
) -> dict[str, Any]:
    """Run the drone environment CAD command and map its sentinel JSON onto the ``auto_dxf`` record shape.

    The CLI only inspects ``regeneration["auto_dxf"]["status"]``, so the environment payload is reported under
    ``environment`` while ``auto_dxf`` keeps ``status`` / ``mode`` / ``steps`` for both regeneration paths.
    """
    command = build_drone_cad_command(project, mode)
    started = time.perf_counter()
    process = subprocess.run(
        command,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        errors="replace",
        env=env,
    )
    stdout = process.stdout or ""
    record: dict[str, Any] = {
        "command": command,
        "returncode": int(process.returncode),
        "seconds": round(time.perf_counter() - started, 1),
        "stdout_tail": stdout[-2000:],
        "stderr_tail": (process.stderr or "")[-2000:],
    }
    payload: dict[str, Any] | None = None
    for line in stdout.splitlines():
        if line.startswith(RESULT_PREFIX):
            try:
                candidate = json.loads(line[len(RESULT_PREFIX) :])
            except ValueError:
                candidate = None
            if isinstance(candidate, dict):
                payload = candidate
    if payload is None:
        record["auto_dxf"] = {
            "status": "failed",
            "mode": "environment",
            "reason": (
                f"{RESULT_PREFIX} line missing or unreadable in the drone CAD output"
            ),
        }
        return record
    record["environment"] = payload
    record["auto_dxf"] = {
        "status": "completed" if payload.get("completed") else "failed",
        "mode": "environment",
        "dxf": (payload.get("published") or {}).get("dxf"),
        "steps": payload.get("steps") or {},
    }
    return record


def _add_scorecard(
    values: dict[str, float], specs: dict[str, dict[str, Any]], scorecard: Any
) -> None:
    if scorecard is None:
        return
    total = float(getattr(scorecard, "score", 0.0) or 0.0)
    values["scorecard_total"] = total
    specs["scorecard_total"] = BASE_SPECS["scorecard_total"].to_dict()
    for name in ("realism", "hygiene"):
        value = getattr(scorecard, name, None)
        if value is not None:
            values[f"scorecard_{name}"] = float(value)
            specs[f"scorecard_{name}"] = BASE_SPECS[f"scorecard_{name}"].to_dict()
    for check in getattr(scorecard, "checks", []) or []:
        key = f"scorecard.{getattr(check, 'id', '')}"
        values[key] = float(getattr(check, "score", 0.0) or 0.0)
        specs[key] = MetricSpec(
            key,
            "higher",
            0.02,
            False,
            False,
            str(getattr(check, "title_en", "") or key),
        ).to_dict()


def _add_elements(
    values: dict[str, float], specs: dict[str, dict[str, Any]], elements: dict[str, Any]
) -> None:
    for key, value in elements.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if not math.isfinite(number):
            continue
        name = f"element.{key}"
        values[name] = number
        specs[name] = ELEMENT_SPEC.to_dict()


def _base_specs(values: dict[str, float], specs: dict[str, dict[str, Any]]) -> None:
    for key, spec in BASE_SPECS.items():
        if key in values:
            specs[key] = spec.to_dict()


def measure_project(
    project: Path | str,
    *,
    label: str,
    mode: str = "measure",
    repo_root: Path | str = REPO_ROOT,
    budget_s: float = 90.0,
    ledger: Path | str | None = None,
    write: bool = True,
    overlay: Path | str | None = None,
    sets: Iterable[str] | None = None,
    photos: bool = True,
    refit_offset: bool = False,
) -> dict[str, Any]:
    """Measure one benchmark shadow; returns the report payload (and writes it when ``write``).

    ``photos``: the scorecard also measures the photo realism (P1c, read-only on the project; working rasters are
    cached outside the project) and, when ``write``, stores ``visual_mismatch_<label>.json`` beside the report.
    ``refit_offset``: deliberately recompute the stored cloud-to-plan offset instead of reusing it."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    project = project_dir(project)
    is_bench = project.name.endswith("_bench")
    if (write or mode in ("scripts", "ai")) and not is_bench:
        raise ValueError(
            f"refusing to write benchmark reports into a non-bench project: {project.name}"
        )
    if write:
        validate_bench_name(project.name)
    overlay_manifest = prepare_overlay(overlay, sets or ())
    overlay_path = overlay_manifest["path"] if overlay_manifest is not None else None
    # New evaluation groups are gated by config/bench.yml (all switches default OFF).  The --set/--overlay
    # manifest is merged here as well because prepare_overlay only exports it to the regeneration subprocess.
    bench_cfg = load_bench_settings(repo_root)
    if overlay_manifest is not None:
        overlay_content = overlay_manifest.get("content") or {}
        bench_overlay = (
            overlay_content.get("bench") if isinstance(overlay_content, dict) else None
        )
        if isinstance(bench_overlay, dict):
            from samcloud.core.configuration import deep_merge

            bench_cfg = deep_merge(bench_cfg, bench_overlay)
    completeness_cfg = bench_cfg.get("completeness") or {}
    cleanliness_cfg = bench_cfg.get("cleanliness") or {}
    needs_instance_data = bool(completeness_cfg.get("enabled")) or (
        bool(cleanliness_cfg.get("enabled")) and bool(cleanliness_cfg.get("auto_zone"))
    )
    started = time.perf_counter()
    regeneration = None
    if mode in ("scripts", "ai"):
        regeneration = regenerate(
            project, mode, repo_root=repo_root, overlay=overlay_path
        )
    measure_start = time.perf_counter()
    kind = project_kind(project)
    notes: list[str] = []
    values: dict[str, float] = {}
    specs: dict[str, dict[str, Any]] = {}
    details: dict[str, Any] = {}
    elements: dict[str, Any] = {}
    scorecard = None
    plan = points = classes = scene = cloud = None
    instance_ids = None
    instance_labels: dict[int, str] = {}
    level = None
    offset = (0.0, 0.0)
    offset_record: dict[str, Any] | None = None

    if kind == "indoor":
        try:
            plan, level = metrics_indoor.load_indoor_plan(project)
            if needs_instance_data:
                points, classes, instance_ids = (
                    metrics_indoor.load_classified_points_and_instances(project)
                )
                instance_labels = metrics_indoor.load_instance_labels(project)
            else:
                points, classes = metrics_indoor.load_classified_points(project)
            wall_mask = classes == metrics_indoor.WALL_CLASS
            if points.shape[1] >= 3:
                wall_mask = wall_mask & (points[:, 2] > 0.3) & (points[:, 2] < 2.0)
            offset_record = resolve_frame_offset(
                project,
                plan=plan,
                wall_points=points[wall_mask][:, :2],
                refit_offset=refit_offset,
                write=write,
                applied_rotation=metrics_indoor.load_alignment_rotation(project),
            )
            if offset_record.get("frame_matches_current") is False:
                notes.append(
                    "stored frame_offset was created for a different plan frame; "
                    "run --refit-offset to recompute"
                )
            offset = tuple(offset_record["offset"])
            result = metrics_indoor.compute_indoor_metrics(
                plan, points, classes, offset=offset
            )
            values.update(metrics_indoor.numeric(result))
            for key in values:
                if key in metrics_indoor.SPECS:
                    specs[key] = metrics_indoor.SPECS[key].to_dict()
            elements = metrics_indoor.element_counts(plan)
            _add_elements(values, specs, elements)
            details.update(
                {
                    "level": level,
                    "offset": list(offset),
                    "offset_source": offset_record.get("source"),
                    "plan_sha256": _plan_sha256(plan),
                    "per_wall": result.get("per_wall"),
                    "furniture_items": result.get("furniture_items"),
                    "kitchen_items": result.get("kitchen_items"),
                }
            )
            if write:
                try:
                    write_label_snapshot(project, label, plan, level)
                except Exception as error:  # noqa: BLE001 - snapshot is helpful, not required
                    notes.append(
                        f"label snapshot failed: {type(error).__name__}: {error}"
                    )
        except Exception as error:  # noqa: BLE001 - always keep the scorecard
            notes.append(f"indoor point fit failed: {type(error).__name__}: {error}")

        try:
            from samcloud.assistant.quality import compute_scorecard

            scorecard = compute_scorecard(
                project,
                level or "level_1",
                kind="indoor",
                budget_s=budget_s,
                photos=photos,
            )
        except Exception as error:  # noqa: BLE001
            notes.append(f"scorecard failed: {type(error).__name__}: {error}")
    else:
        scene_file = None
        try:
            from samcloud.assistant.quality.outdoor import load_scene

            scene, scene_file = load_scene(project, "site")
        except Exception as error:  # noqa: BLE001
            notes.append(f"scene not readable: {type(error).__name__}: {error}")
        try:
            from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud

            cloud = OutdoorCloud.load(project)
        except Exception as error:  # noqa: BLE001
            notes.append(f"working cloud not readable: {type(error).__name__}: {error}")
        result = metrics_drone.compute_drone_metrics(
            project, scene=scene, cloud=cloud, scene_file=scene_file
        )
        values.update(result.get("metrics") or {})
        notes.extend(result.get("notes") or [])
        for key in values:
            if key in metrics_drone.SPECS:
                specs[key] = metrics_drone.SPECS[key].to_dict()
            elif key.startswith("scene.counts."):
                specs[key] = MetricSpec(key, "higher", 0.0, False, False, key).to_dict()
        elements = result.get("details", {}).get("scene") or {}
        if scene is not None:
            elements = metrics_drone.scene_counts(scene)
            details.update(
                {
                    "scene_counts": elements,
                    "dxf_path": result.get("dxf_path"),
                    "buildings": result.get("details", {}).get("buildings"),
                }
            )
        try:
            from samcloud.assistant.quality import compute_scorecard

            scorecard = compute_scorecard(
                project, "site", kind="outdoor", budget_s=budget_s, photos=photos
            )
        except Exception as error:  # noqa: BLE001
            notes.append(f"scorecard failed: {type(error).__name__}: {error}")

    _add_scorecard(values, specs, scorecard)
    _base_specs(values, specs)
    ctx = SimpleNamespace(
        project=project,
        kind=kind,
        plan=plan,
        level=level,
        points=points,
        classes=classes,
        instance_ids=instance_ids,
        instance_labels=instance_labels,
        bench_settings=bench_cfg,
        scene=scene,
        cloud=cloud,
        offset=offset,
        scorecard=scorecard,
        values=dict(values),
    )
    extra_values, extra_specs, extra_notes = collect_metrics(ctx, kind=kind)
    values.update(extra_values)
    specs.update(extra_specs)
    notes.extend(extra_notes)
    # Structured per-room / per-measure output of the gated evaluation groups (only set when enabled).
    for attribute, detail_key in (
        ("completeness_result", "completeness"),
        ("cleanliness_result", "cleanliness"),
        ("wall_sharpness_result", "wall_sharpness"),
        ("gt_result", "ground_truth"),
    ):
        result = getattr(ctx, attribute, None)
        if isinstance(result, dict):
            details[detail_key] = result
    measure_seconds = time.perf_counter() - measure_start
    total_seconds = time.perf_counter() - started
    values["measure_seconds"] = round(measure_seconds, 2)
    values["run_seconds"] = round(total_seconds, 2)
    _base_specs(values, specs)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "label": str(label),
        "project": project.name,
        "project_path": str(project),
        "kind": kind,
        "mode": mode,
        "when": datetime.now(timezone.utc).isoformat(),
        "run_seconds": round(total_seconds, 2),
        "measure_seconds": round(measure_seconds, 2),
        "code": {**git_state(repo_root), "config": config_hashes(repo_root)},
        "scorecard": scorecard.to_dict() if scorecard is not None else None,
        "scorecard_total": values.get("scorecard_total"),
        "realism": values.get("scorecard_realism"),
        "hygiene": values.get("scorecard_hygiene"),
        "element_counts": elements,
        "metrics": values,
        "metric_specs": specs,
        "details": details,
        "frame_offset": offset_record,
        "notes": notes,
        "regeneration": regeneration,
        "overlay": overlay_manifest,
    }
    if write:
        payload["report"] = str(write_report(project, label, payload))
        mismatch = _write_mismatch(project, kind, level, label) if photos else None
        if mismatch is not None:
            payload["visual_mismatch"] = str(mismatch)
        ledger_path = Path(ledger) if ledger else bench_ledger_path(repo_root)
        append_ledger(
            ledger_path,
            {
                "label": str(label),
                "project": project.name,
                "kind": kind,
                "mode": mode,
                "when": payload["when"],
                "scorecard_total": payload["scorecard_total"],
                "realism": payload["realism"],
                "hygiene": payload["hygiene"],
                "report": payload["report"],
                "overlay": overlay_manifest,
            },
        )
        payload["ledger"] = str(ledger_path)
    return payload


def _write_mismatch(
    project: Path, kind: str, level: str | None, label: str
) -> Path | None:
    """``reports/bench/visual_mismatch_<label>.json`` of the photo realism the scorecard measured (None: none)."""
    try:
        from samcloud.assistant.visual import realism

        scope = (level or "level_1") if kind == "indoor" else "site"
        holder = realism.state_for(
            project, "indoor" if kind == "indoor" else "outdoor", scope
        )
        if holder is None or holder.state.result is None:
            return None
        return realism.write_mismatch(
            holder,
            report_path(project, label).with_name(f"visual_mismatch_{label}.json"),
        )
    except Exception:  # noqa: BLE001 - the report stands without the hotspot file
        return None


def summarize(payload: dict[str, Any], *, limit: int = 12) -> str:
    """Short console summary of one measure run."""
    metrics = payload.get("metrics") or {}
    keys = [
        key
        for key in (
            "wall_face_within10cm",
            "wall_face_within20cm",
            "furniture_iou",
            "furniture_items_without_points_count",
            "kitchen_coverage",
            "drone.building_fit",
            "drone.roof_fit_score",
            "dxf.counts.buildings",
            "dxf.counts.windows",
            "dxf.counts.fences",
            "dxf.counts.curbs",
        )
        if key in metrics
    ]
    parts = [f"{key}={metrics[key]:.3f}" for key in keys[:limit]]
    return (
        f"bench: {payload.get('project')} label={payload.get('label')} kind={payload.get('kind')} "
        f"mode={payload.get('mode')}\nscorecard: {payload.get('scorecard_total')} "
        f"({len((payload.get('scorecard') or {}).get('checks') or [])} checks), realism {payload.get('realism')}, "
        f"hygiene {payload.get('hygiene')}\n"
        + " ".join(parts)
        + (f"\nreport: {payload.get('report')}" if payload.get("report") else "")
        + (f"\nledger: {payload.get('ledger')}" if payload.get("ledger") else "")
    )


__all__ = [
    "DRONE_STEPS",
    "MODES",
    "append_ledger",
    "bench_ledger_path",
    "build_auto_dxf_command",
    "build_drone_cad_command",
    "build_overlay_from_sets",
    "config_hashes",
    "frame_offset_path",
    "git_state",
    "label_snapshot_dir",
    "load_frame_offset",
    "load_label_snapshot",
    "measure_project",
    "parse_set_expression",
    "prepare_overlay",
    "project_dir",
    "project_kind",
    "regenerate",
    "remeasure_labels",
    "report_path",
    "resolve_frame_offset",
    "retarget_bench_las_info",
    "summarize",
    "uses_environment_cad",
    "write_frame_offset",
    "write_label_snapshot",
    "write_report",
]
