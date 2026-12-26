# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Shared helpers of the quality checks: building a :class:`Check` from the rule table, running checks safely within a
time budget, small geometry helpers and the knowledge-directory rule."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from samcloud.assistant.quality.model import Check, clamp01
from samcloud.assistant.quality.specs import spec

LOGGER = logging.getLogger(__name__)

DEFAULT_BUDGET_S = 25.0  # a small model; see budget_for
BUDGET_PER_OBJECT_S = 0.4  # measured: 94 s for the whole scorecard of a site with several hundred objects
MAX_BUDGET_S = 1200.0


def budget_for(model: Any) -> float:
    """Time limit of a scorecard by the size of the model: it only stops a hanging check, a big project is judged fully."""
    elements = getattr(model, "elements", None)  # a scene; else the lists of a plan
    groups = [elements] if elements is not None else (vars(model).values() if hasattr(model, "__dict__") else ())
    count = sum(len(group) for group in groups if isinstance(group, (list, tuple, dict)))
    return min(MAX_BUDGET_S, max(DEFAULT_BUDGET_S, BUDGET_PER_OBJECT_S * count))


class Skip(Exception):
    """Raised by a check that has no data to evaluate (the check is listed as skipped)."""


def result(check_id: str, score: float, passed: bool | None = None, details: str = "", element_ids: Iterable[Any] = (),
           *, metrics: dict[str, Any] | None = None, skipped: bool = False) -> Check:
    item = spec(check_id)
    value = clamp01(score)
    return Check(
        id=item.id, title_de=item.title_de, title_en=item.title_en, weight=float(item.weight), score=value,
        passed=(value >= 0.999) if passed is None else bool(passed), details=str(details),
        element_ids=_unique([str(e) for e in element_ids]), skipped=bool(skipped), metrics=dict(metrics or {}),
    )


def skipped(check_id: str, details: str) -> Check:
    return result(check_id, 1.0, True, f"skipped: {details}", skipped=True)


def run_checks(check_ids: Sequence[str], functions: dict[str, Callable[[Any], Check]], ctx: Any,
               *, budget_s: float = DEFAULT_BUDGET_S, started: float | None = None) -> list[Check]:
    """Run every check; a crash gives score 0 ("error: ..."), :class:`Skip` a skipped check, an exhausted time budget
    skips the remaining checks."""
    start = time.monotonic() if started is None else started
    checks: dict[str, Check] = {}
    # Equal weights keep their original order. The report always uses the rule table order.
    for check_id in sorted(check_ids, key=lambda key: spec(key).weight, reverse=True):
        if time.monotonic() - start > budget_s:
            checks[check_id] = skipped(check_id, "time budget of the scorecard used up")
            checks[check_id].metrics["unfinished"] = True
            continue
        function = functions.get(check_id)
        if function is None:
            checks[check_id] = skipped(check_id, "not implemented")
            continue
        try:
            checks[check_id] = function(ctx)
        except Skip as reason:
            checks[check_id] = skipped(check_id, str(reason) or "no data")
        except Exception as error:  # noqa: BLE001 - a broken check never breaks the scorecard
            LOGGER.debug("quality check %s failed", check_id, exc_info=True)
            checks[check_id] = result(check_id, 0.0, False, f"error: {type(error).__name__}: {str(error)[:160]}")
    return [checks[check_id] for check_id in check_ids]


def _unique(values: Iterable[str]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values:
        if value and value not in seen:
            seen[value] = None
    return list(seen)


def id_list(values: Sequence[str], limit: int = 8) -> str:
    values = list(values)
    text = ", ".join(values[:limit])
    if len(values) > limit:
        text += f" (+{len(values) - limit} more)"
    return text


def ratio_score(bad: float, total: float) -> float:
    return 1.0 if total <= 0 else clamp01(1.0 - float(bad) / float(total))


# ------------------------------------------------------------------------------------------------------------ geometry

def finite_points(values: Any) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return np.zeros((0, 2))
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] < 2:
        return np.zeros((0, 2))
    return array[np.all(np.isfinite(array[:, :2]), axis=1)][:, :2]


def cross2(a: Any, b: Any) -> float:
    """z of the 2D cross product (np.cross on 2-vectors is deprecated in NumPy 2)."""
    return float(a[0] * b[1] - a[1] * b[0])


def turn_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Signed turn (degrees) from direction ``a`` to direction ``b``."""
    return math.degrees(math.atan2(float(a[0] * b[1] - a[1] * b[0]), float(a @ b)))


def polygon_of(exterior: Any, holes: Any = None) -> Any:
    """A valid shapely polygon (largest piece) of a ring or None."""
    from shapely.geometry import Polygon
    from shapely.validation import make_valid

    points = finite_points(exterior)
    if len(points) < 3:
        return None
    try:
        rings = [finite_points(hole) for hole in holes or []]
        polygon = Polygon(points, [ring for ring in rings if len(ring) >= 3])
    except (TypeError, ValueError):
        return None
    if polygon.is_empty:
        return None
    if not polygon.is_valid:
        polygon = make_valid(polygon)
    return largest_polygon(polygon)


def largest_polygon(geometry: Any) -> Any:
    from shapely.geometry import Polygon

    if geometry is None or geometry.is_empty:
        return None
    if isinstance(geometry, Polygon):
        return geometry
    parts = [item for item in getattr(geometry, "geoms", []) if isinstance(item, Polygon) and not item.is_empty]
    if not parts:
        nested = [largest_polygon(item) for item in getattr(geometry, "geoms", []) if hasattr(item, "geoms")]
        parts = [item for item in nested if item is not None]
    return max(parts, key=lambda item: item.area) if parts else None


# ------------------------------------------------------------------------------------------------------------ files

def knowledge_dir() -> Path:
    """The local knowledge store (``samcloud.assistant.knowledge.paths.knowledge_dir`` when it exists, else the same rule)."""
    try:
        from samcloud.assistant.knowledge.paths import knowledge_dir as _knowledge_dir

        return Path(_knowledge_dir())
    except Exception:  # noqa: BLE001 - knowledge package missing or broken: same rule here
        override = str(os.environ.get("SAMCLOUD_AI_KNOWLEDGE_DIR") or "").strip()
        if override:
            return Path(override)
        from samcloud.core import secretfile

        return secretfile.config_dir() / "ai_knowledge"


def export_to_plan(path: Path | str, plan: Any) -> Any:
    """``ezdxf`` matrix that moves an exported 2D DXF in original coordinates back to the plan; None for a local one.

    A plan lies in one height, so the move is a turn, a scale and a shift in the drawing plane."""
    path = Path(path)
    try:
        info = json.loads((path.parent / "last_export.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if str(info.get("coordinates") or "local") != "original":
        return None
    from ezdxf.math import Matrix44

    from samcloud.dxf.las_source import Frame
    from samcloud.dxf.writer import frame_scale_and_yaw
    from samcloud.pointcloud.georeference import local_scan_origin

    frame = Frame(np.asarray(plan.frame["origin"], float), float(plan.frame.get("scale_factor", 1.0)),
                  np.asarray(plan.frame["rotation"], float))
    scale, yaw = frame_scale_and_yaw(frame, "original")
    anchor = frame.to_original(np.array([[0.0, 0.0, float(plan.floor_z)]]))[0]
    scan_origin = local_scan_origin(path.parents[3])
    if scan_origin is not None:  # laser scan in a local system: the file has the coordinates of the scan
        anchor = anchor + scan_origin
    return Matrix44.chain(Matrix44.translate(-anchor[0], -anchor[1], 0.0), Matrix44.z_rotate(-math.radians(yaw)),
                          Matrix44.scale(scale, scale, scale))


def plan_modelspace(path: Path | str, plan: Any) -> Any:
    """Model space of an exported 2D DXF in plan coordinates."""
    import ezdxf
    from ezdxf import transform

    space, matrix = ezdxf.readfile(str(path)).modelspace(), export_to_plan(path, plan)
    log = transform.inplace(space, matrix) if matrix is not None else []
    if len(log):
        raise ValueError(f"the DXF cannot be read in plan coordinates: {log.messages()[0]}")
    return space


def project_hash(project_dir: Path | str) -> str:
    """Anonymous project id (shared with the knowledge package): 16 hex characters of the resolved path's hash."""
    try:
        from samcloud.assistant.knowledge.paths import project_hash as _project_hash

        return str(_project_hash(project_dir))
    except Exception:  # noqa: BLE001
        import hashlib

        try:
            text = str(Path(project_dir).resolve())
        except OSError:
            text = str(project_dir)
        return hashlib.sha256(text.replace("\\", "/").lower().encode("utf-8")).hexdigest()[:16]


def mtime(path: Path | None) -> float | None:
    try:
        return None if path is None else path.stat().st_mtime
    except OSError:
        return None


__all__ = ["DEFAULT_BUDGET_S", "Skip", "cross2", "finite_points", "id_list", "knowledge_dir", "largest_polygon", "mtime", "polygon_of",
           "project_hash", "ratio_score", "result", "run_checks", "skipped", "turn_deg"]
