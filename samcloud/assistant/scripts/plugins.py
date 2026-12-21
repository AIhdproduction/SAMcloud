# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Pipeline-plugin slots of the expert-script tournament: they run INSIDE an outdoor reconstruction step.

``samcloud/drone/run_environment.py`` calls :func:`run_step_plugins` at the end of ``_step_pavement`` (slot
``pavement_boundary``) and before the building loop of ``_step_buildings`` (slots ``facade_plane``, ``roof_faces``),
i.e. before the AI review.  Per slot: build the evidence from the step's data, run v0 (the step's own result) and every
active version in the sandbox, judge each with the slot's point-based evaluator
(:func:`samcloud.assistant.scripts.slots.plugin_evidence_score`: realism = fit to the classified points, hygiene =
plausible replacements), and write the best one directly into the step result (no ``edits.json``).  Every run is a
ledger line.  Undo = rerun the step with v0: ``SAMCLOUD_SLOT_PLUGINS=0`` (or ``scripts_tournament: false``).

With the switch off :func:`run_step_plugins` returns the step data unchanged and touches nothing.  Nothing here
raises into the reconstruction.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any, Callable

import numpy as np

from samcloud.assistant.scripts import library
from samcloud.assistant.scripts.config import ScriptSettings, load_script_settings
from samcloud.assistant.scripts.slots import PLUGIN, V0, V0_CODE, PluginResult, Slot, plausible_plane, plausible_ring, \
    plugin_evidence_score, slots_for

LOGGER = logging.getLogger(__name__)

ENV_PLUGINS = "SAMCLOUD_SLOT_PLUGINS"
MAX_POINTS = 6000
MAX_RING = 200


def plugins_enabled(settings: ScriptSettings | None = None) -> bool:
    value = str(os.environ.get(ENV_PLUGINS, "") or "").strip().lower()
    if value in ("0", "off", "false", "no", "v0"):
        return False
    settings = settings or load_script_settings()
    return bool(settings.scripts_tournament and settings.scripts_enabled)


def _r(value: Any, digits: int = 3) -> float:
    return round(float(value), digits)


def _sample(rows: np.ndarray, limit: int) -> np.ndarray:
    if len(rows) <= limit:
        return rows
    return rows[np.linspace(0, len(rows) - 1, limit).astype(int)]


# ---------------------------------------------------------------------------------------------- evidence
def pavement_evidence(polygons: list[Any], ps: Any, curbs: list[Any] | None, slot: Slot) -> dict[str, Any] | None:
    """Evidence of ``pavement_boundary`` from the pavement step: polygons + the classified points around them."""
    if not polygons:
        return None
    try:
        from samcloud.environment.pavement import KIND_CODES
    except Exception:  # noqa: BLE001
        KIND_CODES = {}
    kinds = sorted(KIND_CODES)
    items = []
    for polygon in polygons:
        geometry = getattr(polygon, "polygon", None)
        if geometry is None or geometry.is_empty:
            continue
        ring = np.asarray(geometry.exterior.coords, dtype=float)[:-1]
        if len(ring) > MAX_RING:
            ring = ring[np.linspace(0, len(ring) - 1, MAX_RING).astype(int)]
        items.append({"id": getattr(polygon, "pavement_id", None), "kind": str(getattr(polygon, "kind", "")),
                      "ring": [[_r(x), _r(y)] for x, y in ring[:, :2]], "area_m2": _r(geometry.area, 2)})
    if not items:
        return None
    points: list[list[float]] = []
    try:
        xyz = np.asarray(ps.xyz, dtype=float)
        classes = np.asarray(ps.classes)
        flags = np.full(len(xyz), -1, dtype=int)
        for index, kind in enumerate(kinds):
            flags[np.isin(classes, np.asarray(list(KIND_CODES[kind]), dtype=classes.dtype))] = index
        x0 = min(min(p[0] for p in item["ring"]) for item in items) - 1.0
        x1 = max(max(p[0] for p in item["ring"]) for item in items) + 1.0
        y0 = min(min(p[1] for p in item["ring"]) for item in items) - 1.0
        y1 = max(max(p[1] for p in item["ring"]) for item in items) + 1.0
        mask = (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1)
        rows = np.column_stack((xyz[mask, 0], xyz[mask, 1], flags[mask]))
        points = [[_r(x), _r(y), int(k)] for x, y, k in _sample(rows, MAX_POINTS)]
    except Exception as error:  # noqa: BLE001 - evidence without points still lists the polygons
        LOGGER.debug("pavement plugin evidence: no points (%s)", error)
    curb_rows = []
    for curb in curbs or []:
        pts = np.asarray(getattr(curb, "points", []), dtype=float).reshape(-1, 3)
        if len(pts):
            curb_rows.append([[_r(v) for v in point] for point in pts[:100]])
    return {"slot": slot.name, "kind": "outdoor", "units": "metres", "frame": "local metres", "task": slot.task,
            "params": dict(slot.params), "kinds": kinds, "items": items, "points": points, "curbs": curb_rows[:60]}


def building_evidence(instances: list[Any], ps: Any, slot: Slot) -> dict[str, Any] | None:
    """Evidence of ``facade_plane`` / ``roof_faces`` from the building instances of the buildings step."""
    items: list[dict[str, Any]] = []
    rows: list[np.ndarray] = []
    key = "facades" if slot.name == "facade_plane" else "roof_planes"
    band = float(slot.params.get("band_m", 0.5))
    for instance in instances or []:
        building = int(getattr(instance, "building_id", -1))
        planes = list(getattr(instance, key, None) or [])
        if not planes:
            continue
        try:
            points = np.asarray(ps.xyz, dtype=float)[np.asarray(instance.point_indices, dtype=int)]
        except Exception:  # noqa: BLE001
            points = np.zeros((0, 3))
        for index, plane in enumerate(planes):
            normal = np.asarray(getattr(plane, "normal", [0, 0, 1]), dtype=float)
            inliers = getattr(plane, "inliers", None)
            item = {"building_id": building, "index": index, "normal": [_r(v, 5) for v in normal],
                    "d": _r(getattr(plane, "d", 0.0), 4), "rmse": _r(getattr(plane, "rmse", 0.0) or 0.0, 4),
                    "inliers": len(inliers) if inliers is not None else 0}
            if slot.name == "facade_plane":
                segment = getattr(plane, "segment", None)
                if segment is not None and not segment.is_empty:
                    item["segment"] = [[_r(x), _r(y)] for x, y in np.asarray(segment.coords, dtype=float)[:, :2]]
                item["z_min"], item["z_max"] = _r(getattr(plane, "z_min", 0.0)), _r(getattr(plane, "z_max", 0.0))
            else:
                outline = getattr(plane, "outline", None)
                if outline is not None and not outline.is_empty:
                    ring = np.asarray(outline.exterior.coords, dtype=float)[:-1]
                    item["outline"] = [[_r(x), _r(y)] for x, y in ring[:MAX_RING, :2]]
                item["slope_deg"] = _r(getattr(plane, "slope_deg", 0.0), 2)
            items.append(item)
            if len(points):
                distance = np.abs(points @ normal + float(getattr(plane, "d", 0.0)))
                near = points[distance < band]
                if len(near):
                    rows.append(np.column_stack((near, np.full(len(near), building))))
    if not items:
        return None
    sample = _sample(np.vstack(rows), MAX_POINTS) if rows else np.zeros((0, 4))
    return {"slot": slot.name, "kind": "outdoor", "units": "metres", "frame": "local metres", "task": slot.task,
            "params": dict(slot.params), "items": items,
            "points": [[_r(x), _r(y), _r(z), int(b)] for x, y, z, b in sample]}


# ----------------------------------------------------------------------------------------------- applying
def apply_pavement(polygons: list[Any], result: PluginResult, params: dict[str, Any]) -> tuple[list[Any], int]:
    """New pavement polygon list with the replaced rings (plausible ones only); ``(polygons, replaced)``."""
    from dataclasses import replace as dc_replace

    from shapely.geometry import Polygon

    by_id = {str(row["id"]): row for row in result.replace}
    out, replaced = [], 0
    for polygon in polygons:
        row = by_id.get(str(getattr(polygon, "pavement_id", None)))
        if row is None:
            out.append(polygon)
            continue
        old = list(polygon.polygon.exterior.coords)[:-1]
        if not plausible_ring(old, row["ring"], float(params.get("max_area_change", 0.5))):
            out.append(polygon)
            continue
        try:
            out.append(dc_replace(polygon, polygon=Polygon(row["ring"]), reason=(polygon.reason + " slot:pavement_boundary").strip()))
            replaced += 1
        except Exception:  # noqa: BLE001
            out.append(polygon)
    return out, replaced


def apply_planes(instances: list[Any], result: PluginResult, slot: Slot) -> tuple[list[Any], int]:
    """Instances with the replaced facade / roof planes (copies; plausible replacements only)."""
    from dataclasses import replace as dc_replace

    key = "facades" if slot.name == "facade_plane" else "roof_planes"
    rows = {(row["building_id"], row["index"]): row for row in result.replace}
    out, replaced = [], 0
    for instance in instances:
        building = int(getattr(instance, "building_id", -1))
        planes = list(getattr(instance, key, None) or [])
        changed = False
        for index, plane in enumerate(planes):
            row = rows.get((building, index))
            if row is None:
                continue
            old = {"normal": list(np.asarray(plane.normal, dtype=float)), "d": float(plane.d)}
            if not plausible_plane(old, row, slot.name, slot.params):
                continue
            normal = np.asarray(row["normal"], dtype=float)
            updates: dict[str, Any] = {"normal": normal, "d": float(row["d"])}
            segment = getattr(plane, "segment", None)
            if slot.name == "facade_plane" and segment is not None and not segment.is_empty:
                from shapely.geometry import LineString

                horizontal = normal[:2] / max(1e-9, float(np.linalg.norm(normal[:2])))
                coords = np.asarray(segment.coords, dtype=float)[:, :2]
                # project the trace onto the new plane in plan (n . p + d = 0 with z dropped for a vertical plane)
                shift = (coords @ normal[:2] + float(row["d"])) / max(1e-9, float(np.linalg.norm(normal[:2])))
                updates["segment"] = LineString(coords - np.outer(shift, horizontal))
            try:
                planes[index] = dc_replace(plane, **updates)
                changed = True
                replaced += 1
            except Exception:  # noqa: BLE001
                continue
        out.append(dc_replace(instance, **{key: planes}) if changed else instance)
    return out, replaced


# --------------------------------------------------------------------------------------------------- run
def _versions(slot: Slot) -> list[tuple[str, str | None, str]]:
    versions = [(V0, None, V0_CODE)]
    for meta in library.active_versions(slot.name):
        _meta, code = library.load_version(slot.name, str(meta["id"]))
        if code:
            versions.append((str(meta["id"]), meta.get("parent"), code))
    return versions


def plugin_tournament(slot: Slot, evidence: dict[str, Any], *, settings: ScriptSettings | None = None,
                      versions: list[tuple[str, str | None, str]] | None = None) -> tuple[Any, list[Any]]:
    """``(winning VersionRun or None for v0, all runs)``: the best evaluator score with hygiene 1 that beats v0."""
    from samcloud.assistant.scripts.tournament import run_version

    settings = settings or load_script_settings()
    runs = []
    for version, parent, code in versions if versions is not None else _versions(slot):
        run = run_version(slot, code, evidence, settings, version=version, parent=parent)
        if run.ok:
            run.evaluation = plugin_evidence_score(evidence, run.plugin or PluginResult(), slot.name)
        runs.append(run)
    v0 = next(run for run in runs if run.version == V0)
    base = v0.evaluation or plugin_evidence_score(evidence, PluginResult(), slot.name)
    for run in runs:
        if run.ok and run.evaluation:
            run.deltas = {"total": round(run.evaluation["score"] - base["score"], 4),
                          "realism": round((run.evaluation["realism"] - base["realism"]) * 100.0, 4),
                          "hygiene": round((run.evaluation["hygiene"] - base["hygiene"]) * 100.0, 4)}
            run.better = bool(run.plugin and run.plugin.replace and run.evaluation["hygiene"] >= 1.0 - 1e-9
                              and run.deltas["total"] >= settings.scripts_tournament_min_gain)
    stats = library.version_stats(slot.name)
    candidates = sorted((run for run in runs if run.better),
                        key=lambda run: (-run.delta_total, len(run.plugin.replace), -int((stats.get(run.version) or {}).get("wins") or 0),
                                         library.version_number(run.version)))
    if candidates:
        candidates[0].win = True
        return candidates[0], runs
    v0.win = True
    return None, runs


def run_step_plugins(step: str, data: Any, *, project: Any = None, ps: Any = None, extra: dict[str, Any] | None = None,
                     settings: ScriptSettings | None = None, log: Callable[[str], None] | None = None,
                     versions: dict[str, list[tuple[str, str | None, str]]] | None = None) -> tuple[Any, dict[str, Any]]:
    """Run the plugin slots of one reconstruction step on its data and return ``(data, report)``.

    ``step="pavement"``: ``data`` = the list of :class:`PavementPolygon` (``extra["curbs"]`` optional);
    ``step="buildings"``: ``data`` = the building instances.  Off -> ``(data, {})`` unchanged.  Never
    raises: any failure returns the step's own data."""
    settings = settings or load_script_settings()
    log = log or (lambda _text: None)
    if not plugins_enabled(settings):
        return data, {}
    report: dict[str, Any] = {"step": step, "slots": {}}
    run_id = time.strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]
    try:
        from samcloud.assistant.knowledge.paths import project_hash

        phash = project_hash(project) if project is not None else "unknown"
    except Exception:  # noqa: BLE001
        phash = "unknown"
    current = data
    for slot in slots_for("outdoor", PLUGIN, step=step):
        try:
            if step == "pavement":
                evidence = pavement_evidence(list(current or []), ps, (extra or {}).get("curbs"), slot)
            else:
                evidence = building_evidence(list(current or []), ps, slot)
            if evidence is None:
                report["slots"][slot.name] = {"status": "no_focus"}
                continue
            library.save_evidence(slot.name, phash, evidence)
            winner, runs = plugin_tournament(slot, evidence, settings=settings,
                                             versions=(versions or {}).get(slot.name))
            replaced = 0
            if winner is not None:
                if step == "pavement":
                    current, replaced = apply_pavement(list(current), winner.plugin, slot.params)
                else:
                    current, replaced = apply_planes(list(current), winner.plugin, slot)
            from samcloud.assistant.scripts.tournament import SlotOutcome, ledger_rows

            outcome = SlotOutcome(slot.name, runs, winner.version if winner else V0, [], None, None)
            library.append_ledger(slot.name, ledger_rows(outcome, run_id=run_id, project_hash=phash, kind="outdoor",
                                                         applied=replaced > 0))
            retired = library.retire(slot.name, settings=settings)
            report["slots"][slot.name] = {"status": "ok", "winner": outcome.winner, "replaced": replaced,
                                          "versions": len(runs), "retired": [item["version"] for item in retired],
                                          "deltas": winner.deltas if winner else {}}
            log(f"slot plugin {slot.name}: winner {outcome.winner}, {replaced} replacements, {len(runs)} versions")
        except Exception as error:  # noqa: BLE001 - the step keeps its own result
            LOGGER.warning("slot plugin %s failed (%s: %s)", slot.name, type(error).__name__, error, exc_info=True)
            report["slots"][slot.name] = {"status": "failed", "error": f"{type(error).__name__}: {error}"[:300]}
    return current, report


__all__ = ["ENV_PLUGINS", "apply_pavement", "apply_planes", "building_evidence", "pavement_evidence", "plugin_tournament",
           "plugins_enabled", "run_step_plugins"]
