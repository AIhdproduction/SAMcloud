# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""QA of an assistant proposal against the automatic baseline plan.

The proposal's plan goes through the real export chain (``build_scene`` -> ``write_ifc`` -> ``validate_ifc``: IDS,
EXPRESS, re-import with the scene) and the SAMcloud plan checks (``plan_violations``, openings plan-vs-IFC, room
areas, wall overlaps after joins, openings flush with their wall) plus a check that every opening stays on its host
wall and that no room / slab outline leaves the plan (:func:`room_outline_findings`: a spike kilometres long from a corner
of nearly parallel walls keeps a plausible area, so only the extent and the perimeter show it).  Real projects already have findings, so only findings that the baseline does not have count: ``ok`` is True
when there is no new finding.  Findings are normalised to comparable dicts (``check``, ``subject``, ``detail``);
magnitudes are kept in ``detail`` and ignored by the comparison.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from samcloud.bim.plan_model import BuildingPlan

LOGGER = logging.getLogger(__name__)

OPENING_OFF_WALL_M = 0.02  # an opening centre may sit this far outside its host wall band
OUTLINE_MARGIN_M = 5.0  # a room / slab outline may reach this far beyond the bounding box of the plan's walls and rooms
PERIMETER_GROWTH = 3.0  # a room whose perimeter grows by more than this factor through an edit is broken (spike)
_FIXED_TIMESTAMP = datetime(2000, 1, 1, tzinfo=timezone.utc)
_BASELINE_CACHE: "OrderedDict[str, list[dict[str, Any]]]" = OrderedDict()
_BASELINE_CACHE_SIZE = 4
_CACHE_LOCK = threading.Lock()


@dataclass
class QaResult:
    ok: bool
    new_findings: list[dict[str, Any]]
    findings: list[dict[str, Any]]
    ifc_path: Path | None
    baseline_findings: int = 0
    summary: str = ""
    runtime_s: float = 0.0
    counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "new_findings": self.new_findings, "findings": self.findings,
                "ifc_path": None if self.ifc_path is None else str(self.ifc_path), "baseline_findings": self.baseline_findings,
                "summary": self.summary, "runtime_s": self.runtime_s, "counts": dict(self.counts)}


def _plan_hash(plan: BuildingPlan) -> str:
    return hashlib.sha256(json.dumps(plan.to_dict(), sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def _strip_numbers(text: str) -> str:
    return re.sub(r"#\d+", "#", re.sub(r"-?\d+(\.\d+)?(e-?\d+)?", "N", str(text)))


def _finding(check: str, subject: str, detail: Any = None) -> dict[str, Any]:
    return {"check": check, "subject": subject, "detail": detail}


def finding_key(finding: dict[str, Any]) -> str:
    return f"{finding.get('check')}|{finding.get('subject')}"


def _opening_wall_findings(plan: BuildingPlan) -> list[dict[str, Any]]:
    from samcloud.assistant.edits import find_element, opening_overhang_m, wall_band
    from shapely.geometry import Point

    upm = plan.units_per_metre or 1.0
    findings = []
    for opening in plan.openings:
        if not opening.host_wall_id:
            continue
        host = find_element(plan, opening.host_wall_id)
        if host is None or host[0] != "wall":
            findings.append(_finding("opening_host_missing", opening.id, {"host": opening.host_wall_id}))
            continue
        overhang = opening_overhang_m(plan, opening) or 0.0
        if overhang > OPENING_OFF_WALL_M:
            findings.append(_finding("opening_outside_wall", opening.id, {"overhang_m": round(overhang, 3)}))
        distance = wall_band(host[1], upm).distance(Point(opening.center[0], opening.center[1])) / upm
        if distance > OPENING_OFF_WALL_M:
            findings.append(_finding("opening_off_wall", opening.id, {"distance_m": round(distance, 3)}))
    return findings


def _ring_stats(points: Any) -> tuple[float, float, float, float, float] | None:
    """(min x, min y, max x, max y, perimeter) of a ring in its own units; None for an unusable ring."""
    import numpy as np

    try:
        ring = np.asarray(points, dtype=float)
        ring = ring.reshape(-1, ring.shape[-1])[:, :2]
    except (TypeError, ValueError, IndexError):
        return None
    if len(ring) < 3:
        return None
    if not np.isfinite(ring).all():  # a broken outline: infinitely far out
        return -float("inf"), -float("inf"), float("inf"), float("inf"), float("inf")
    closed = np.vstack([ring, ring[:1]])
    perimeter = float(np.hypot(*np.diff(closed, axis=0).T).sum())
    return float(ring[:, 0].min()), float(ring[:, 1].min()), float(ring[:, 0].max()), float(ring[:, 1].max()), perimeter


def plan_bounds_m(plan: BuildingPlan, reference: BuildingPlan | None = None) -> tuple[float, float, float, float] | None:
    """Bounding box (plan metres) of the walls of ``plan`` and of the walls and room outlines of ``reference`` (the plan
    before the edit, whose outlines are known to be sane); None for an empty plan."""
    import numpy as np

    upm = plan.units_per_metre or 1.0
    points: list[Any] = []
    for source in (plan, reference):
        if source is None:
            continue
        for wall in source.walls:
            points.extend(wall.centreline or [])
    if reference is not None:
        for room in reference.rooms:
            points.extend((room.polygon or {}).get("exterior") or [])
    if not points:
        for room in plan.rooms:  # no walls at all: the rooms themselves (medians keep a spike out of the box)
            points.extend((room.polygon or {}).get("exterior") or [])
        if not points:
            return None
    array = np.asarray(points, dtype=float)[:, :2] / upm
    array = array[np.isfinite(array).all(axis=1)]
    if not len(array):
        return None
    return float(array[:, 0].min()), float(array[:, 1].min()), float(array[:, 0].max()), float(array[:, 1].max())


def room_outline_findings(plan: BuildingPlan, baseline: BuildingPlan | None = None) -> list[dict[str, Any]]:
    """Rooms (and closed wall bodies) of ``plan`` whose outline is broken: it leaves the bounding box of the plan by more
    than :data:`OUTLINE_MARGIN_M` (a spike from a corner of nearly parallel walls reaches kilometres out while the area
    stays plausible), or the room's perimeter grew by more than :data:`PERIMETER_GROWTH` x against ``baseline``.  The
    detail text names the room."""
    upm = plan.units_per_metre or 1.0
    bounds = plan_bounds_m(plan, baseline)
    before = {room.id: room for room in baseline.rooms} if baseline is not None else {}
    findings: list[dict[str, Any]] = []

    def outside(stats: tuple[float, float, float, float, float]) -> float:
        if bounds is None:
            return 0.0
        x0, y0, x1, y1 = (value / upm for value in stats[:4])
        return max(bounds[0] - x0, bounds[1] - y0, x1 - bounds[2], y1 - bounds[3], 0.0)

    for room in plan.rooms:
        label = f"room {room.id} ({room.name})"
        rings = [(room.polygon or {}).get("exterior") or [], *((room.polygon or {}).get("holes") or [])]
        stats = _ring_stats(rings[0])
        if stats is None:
            continue
        reach = max(outside(item) for item in (_ring_stats(ring) for ring in rings) if item is not None)
        perimeter = stats[4] / upm
        if reach > OUTLINE_MARGIN_M:
            findings.append(_finding("room_outline", room.id,
                                     f"{label}: the outline reaches {reach:.0f} m beyond the plan (perimeter "
                                     f"{perimeter:.0f} m): a spike, the edit broke this room"))
            continue
        old = before.get(room.id)
        old_stats = _ring_stats((old.polygon or {}).get("exterior") or []) if old is not None else None
        if old_stats is not None and old_stats[4] > 0 and stats[4] > PERIMETER_GROWTH * old_stats[4]:
            findings.append(_finding("room_outline", room.id,
                                     f"{label}: the perimeter grew from {old_stats[4] / upm:.1f} m to {perimeter:.1f} m "
                                     f"(more than {PERIMETER_GROWTH:.0f}x): the edit broke this room's outline"))
    for index, body in enumerate(plan.wall_bodies or []):
        stats = _ring_stats((body or {}).get("exterior") or [])
        if stats is not None and outside(stats) > OUTLINE_MARGIN_M:
            findings.append(_finding("wall_body_outline", str(index),
                                     f"wall body {index}: the outline reaches {outside(stats):.0f} m beyond the plan"))
    return findings


def _scene_outline_findings(plan: BuildingPlan, scene: Any) -> list[dict[str, Any]]:
    """Spaces and slabs of the built scene (what the IFC gets) whose outline is far larger than the plan: the room
    clipping against the walls can create the spike even when the plan room is still sane."""
    bounds = plan_bounds_m(plan)
    if bounds is None:
        return []
    limit = max(bounds[2] - bounds[0], bounds[3] - bounds[1]) + 2.0 * OUTLINE_MARGIN_M
    rooms = {room.id: room for room in plan.rooms}
    upm = plan.units_per_metre or 1.0
    findings: list[dict[str, Any]] = []
    for element in getattr(scene, "elements", {}).values():
        outline = getattr(getattr(element, "params", None), "outline", None)
        stats = _ring_stats(outline) if outline else None
        if stats is None:
            continue
        extent = max(stats[2] - stats[0], stats[3] - stats[1])
        kind = type(element).__name__.replace("Element", "").lower()
        tag = str(getattr(element, "tag", "") or "").split(".")[0]
        room = rooms.get(tag) or rooms.get(str((getattr(element, "properties", None) or {}).get("PlanRoomId", "")))
        label = f"{kind} of room {room.id} ({room.name})" if room is not None else f"{kind} {getattr(element, 'name', '') or element.id}"
        if extent > limit:
            findings.append(_finding("scene_outline", f"{kind}|{tag or getattr(element, 'name', '')}",
                                     f"{label}: its outline is {extent:.0f} m across, the plan only {limit - 2 * OUTLINE_MARGIN_M:.0f} m: "
                                     "a spike, the IFC would be unusable"))
            continue
        if room is not None and kind == "space":
            plan_stats = _ring_stats((room.polygon or {}).get("exterior") or [])
            if plan_stats is not None and plan_stats[4] > 0 and stats[4] > PERIMETER_GROWTH * plan_stats[4] / upm:
                findings.append(_finding("scene_outline", f"{kind}|{tag}",
                                         f"{label}: its perimeter is {stats[4]:.0f} m, the plan room has "
                                         f"{plan_stats[4] / upm:.0f} m: the outline is broken"))
    return findings


def plan_findings(plan: BuildingPlan, work_dir: Path | str, name: str = "proposal") -> tuple[list[dict[str, Any]], Path | None, dict[str, Any]]:
    """(normalised findings, IFC path, raw QA payload) of one plan through the export chain into ``work_dir``."""
    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.core.qa.validate import validate_ifc
    from samcloud.bim.export import _qa_payload
    from samcloud.bim.scene_builder import build_scene

    started = time.perf_counter()
    directory = Path(work_dir)
    directory.mkdir(parents=True, exist_ok=True)
    findings: list[dict[str, Any]] = []
    try:
        scene = build_scene(plan)
        ifc_path = directory / f"{name}.ifc"
        export = write_ifc(scene, ifc_path, timestamp=_FIXED_TIMESTAMP)
        report = validate_ifc(ifc_path, scene=scene, export_result=export, reports_dir=directory / f"{name}_reports")
        qa = _qa_payload(plan, scene, export, report, started, ifc_path)
    except Exception as error:  # noqa: BLE001 - a plan the export chain cannot handle is itself the finding
        LOGGER.warning("assistant QA: export chain failed (%s)", type(error).__name__)
        findings.append(_finding("export_failed", type(error).__name__, str(error)[:300]))
        return findings + _opening_wall_findings(plan), None, {}
    try:
        findings.extend(_scene_outline_findings(plan, scene))
    except Exception as error:  # noqa: BLE001 - the other checks still count
        LOGGER.info("assistant QA: scene outline check failed (%s)", type(error).__name__)
    for failure in qa.get("ids_failure_details") or []:
        findings.append(_finding("ids", f"{failure.get('specification')}|{failure.get('requirement')}|{failure.get('ifc_class')}|{failure.get('tag') or failure.get('name')}",
                                 failure.get("reason")))
    for item in qa.get("express_finding_details") or []:
        klass = re.search(r"Ifc\w+", str(item.get("instance", "")))
        findings.append(_finding("express", f"{item.get('type')}|{item.get('attribute')}|{klass.group(0) if klass else ''}|{_strip_numbers(item.get('message', ''))[:120]}",
                                 item.get("message")))
    for item in qa.get("reimport_mismatches") or []:
        findings.append(_finding("reimport", f"{item.get('check')}|{item.get('element_id')}|{_strip_numbers(item.get('message', ''))[:120]}", item.get("message")))
    for item in qa.get("wall_overlaps") or []:
        findings.append(_finding("wall_overlap", "|".join(sorted([str(item.get("a")), str(item.get("b"))])), {"area_m2": item.get("area_m2")}))
    for item in (qa.get("openings_consistency") or {}).get("errors") or []:
        findings.append(_finding("opening_consistency", f"{item.get('kind')}|{item.get('id')}", item.get("reason")))
    for item in (qa.get("door_invariants") or {}).get("violations") or []:
        findings.append(_finding("door_invariant", f"{item.get('rule')}|{item.get('opening')}", item.get("reason")))
    flush = qa.get("opening_flush") or {}
    for item in flush.get("steps") or []:
        findings.append(_finding("opening_flush", f"{item.get('kind')}|{item.get('opening')}|{item.get('where')}", {"step_m": item.get("step_m")}))
    for item in flush.get("blocked_spans") or []:
        findings.append(_finding("opening_span", f"{item.get('kind')}|{item.get('opening')}|{item.get('wall')}", {"overlap_m": item.get("overlap_m")}))
    for item in (qa.get("room_area_check") or {}).get("errors") or []:
        findings.append(_finding("room_area", f"{item.get('room')}", {"plan_m2": item.get("plan_m2"), "ifc_m2": item.get("ifc_m2")}))
    findings.extend(_opening_wall_findings(plan))
    return findings, ifc_path, qa


def _baseline(baseline: BuildingPlan, work_dir: Path) -> list[dict[str, Any]]:
    key = _plan_hash(baseline)
    with _CACHE_LOCK:
        cached = _BASELINE_CACHE.get(key)
        if cached is not None:
            _BASELINE_CACHE.move_to_end(key)
            return cached
    findings, _path, _qa = plan_findings(baseline, work_dir, "baseline")
    with _CACHE_LOCK:
        _BASELINE_CACHE[key] = findings
        while len(_BASELINE_CACHE) > _BASELINE_CACHE_SIZE:
            _BASELINE_CACHE.popitem(last=False)
    return findings


def run_qa(plan: BuildingPlan, *, baseline: BuildingPlan | None, work_dir: Path) -> QaResult:
    """QA of ``plan``; only findings that ``baseline`` does not have count (``ok`` = no new finding)."""
    started = time.perf_counter()
    work_dir = Path(work_dir)
    findings, ifc_path, qa = plan_findings(plan, work_dir, "proposal")
    # a room / slab outline that leaves the plan or whose perimeter explodes (never present in the baseline's list)
    findings.extend(room_outline_findings(plan, baseline))
    base_findings = _baseline(baseline, work_dir) if baseline is not None else []
    available = Counter(finding_key(item) for item in base_findings)
    new: list[dict[str, Any]] = []
    for item in findings:
        key = finding_key(item)
        if available[key] > 0:
            available[key] -= 1
        else:
            new.append(item)
    summary = qa.get("summary", "") if qa else "export chain failed"
    return QaResult(not new, new, findings, ifc_path, len(base_findings), summary, round(time.perf_counter() - started, 3),
                    dict(qa.get("counts") or {}) if qa else {})
