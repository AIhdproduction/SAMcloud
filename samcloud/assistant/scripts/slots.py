# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Task slots of the expert-script tournament (P3): what a slot works on, what it returns and how it is judged.

A **slot** is one recurring modelling task ("the kitchen run along a wall", "the facade plane of a building").  Every
slot keeps competing **versions** in the local library (:mod:`samcloud.assistant.scripts.library`); ``v0`` is the
built-in pipeline itself (a no-op that is never stored and never retired).  Two output kinds exist:

* ``ops`` slots return edit ops (the same ops and parameters as the review's edit tools).  They run in the review
  (:mod:`samcloud.assistant.scripts.tournament`) before the object batches; every result is scored on a COPY of the
  plan / scene (QA gate + quality scorecard: realism and hygiene), the best one is stored through the edit history
  (``edits.json``), so it can be undone like every AI edit.
* ``plugin`` slots return new geometry for one step of the outdoor reconstruction (:class:`PluginResult`).  They run
  inside that step (``samcloud/drone/run_environment.py``: ``pavement`` / ``buildings``) BEFORE the AI review, are
  judged by the slot's point-based evaluator, and the winner is written into the step result directly and logged in
  the ledger (NOT through ``edits.json``).  Undo = run the step again with v0 (``SAMCLOUD_SLOT_PLUGINS=0``).

Ceiling decision (P3 start, 2026-12-02): ``indoor.ceiling`` is an ``ops`` slot.  ``set_room_heights`` (ceiling height,
``ceiling_from_points``, ``flat`` to remove a wrong slope) and ``set_room_polygon`` (the outline the ceiling follows)
cover the ceiling height and outline cases the review has seen.  Creating a NEW slope and closing over wall tops
(``cover_walls``) live in ``samcloud/bim`` (``scene_builder``), which this package must not touch; they stay an open
point for a later ceiling plugin.

The script contract (every version)::

    def run(evidence):          # evidence = the slot's evidence package (see slot_evidence.py), plain JSON
        return [ {"op": ..., "target": ..., "params": {...}, "reason": ...}, ... ]   # ops slot
        return {"replace": [...], "notes": "..."}                                    # plugin slot (PluginResult)

The version runs in the existing sandbox (static check, separate process, no network, no files outside its temp
dir, no app imports, time + memory limit); ``evidence["params"]`` holds the slot's default parameters.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

OPS = "ops"
PLUGIN = "plugin"
V0 = "v0"

# --------------------------------------------------------------------------------------------------- the v0 code
V0_CODE = '''def run(evidence):
    return []
'''

# a template the AI gets when only v0 exists (it must write real logic; returning [] is rejected as a duplicate of v0)
TEMPLATE_OPS = '''import numpy as np

def run(evidence):
    ops = []
    for element in evidence.get("focus", []):
        points = np.asarray(element.get("points") or [], dtype=float).reshape(-1, 5)  # x, y, z, class, instance
        if len(points) < evidence["params"].get("min_points", 20):
            continue
        # ... measure the element against its points / lines / hotspots and propose an op ...
    return ops
'''

TEMPLATE_PLUGIN = '''import numpy as np

def run(evidence):
    replace = []
    # ... fit better geometry from evidence["items"] / evidence["points"] ...
    return {"replace": replace, "notes": ""}
'''


@dataclass(frozen=True)
class Slot:
    """One task slot (see the module doc).

    ``types`` / ``labels`` select the focus elements of an ops slot from the element list (type in ``types`` and,
    when ``labels`` is set, the label / class matching that regex); ``context_types`` are the neighbours that come with
    them (no points).  ``ops`` limits the edit ops a version may return.  ``step`` names the outdoor reconstruction
    step of a plugin slot.  ``params`` are the default parameters handed to every version."""

    name: str
    kind: str  # indoor | outdoor
    output: str  # ops | plugin
    title: str
    task: str
    types: tuple[str, ...] = ()
    labels: str = ""
    context_types: tuple[str, ...] = ()
    ops: tuple[str, ...] = ()
    step: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    cluster_hint: str = ""  # regex on unmodelled cluster rows (group / kind guess) that belong to the slot

    @property
    def key(self) -> str:
        return self.name

    def input_spec(self) -> dict[str, Any]:
        """What the slot reads (for the AI's prompt and the docs)."""
        if self.output == PLUGIN:
            return {"step": self.step, "evidence": PLUGIN_EVIDENCE.get(self.name, "")}
        return {"focus_types": list(self.types), "focus_labels": self.labels or "*", "context_types": list(self.context_types),
                "evidence": "focus elements (row, outline, z range, classified points x/y/z/class/instance, 3D lines, "
                            "realism hotspots), neighbours, unmodelled clusters, scorecard headlines, params"}

    def allows(self, op: str) -> bool:
        return not self.ops or str(op) in self.ops

    def selects(self, row: dict[str, Any]) -> bool:
        """True when an element row is a focus element of this ops slot."""
        if self.output != OPS:
            return False
        element_type = str(row.get("type") or row.get("kind") or "").lower()
        if self.types and not any(element_type == item or element_type.startswith(item) for item in self.types):
            return False
        if self.labels:
            text = " ".join(str(row.get(key) or "") for key in ("type", "label", "class", "furniture_class", "name", "category"))
            return re.search(self.labels, text, flags=re.IGNORECASE) is not None
        return True

    def in_context(self, row: dict[str, Any]) -> bool:
        element_type = str(row.get("type") or row.get("kind") or "").lower()
        return any(element_type == item or element_type.startswith(item) for item in self.context_types)


PLUGIN_EVIDENCE = {
    "pavement_boundary": "items = pavement polygons {id, kind, ring}; points = [x, y, kind index or -1] around them; "
                         "kinds = kind names; curbs = curb axes [[x, y, z], ...]",
    "facade_plane": "items = facade planes {building_id, index, normal, d, z_min, z_max, segment}; points = facade "
                    "band points [x, y, z, building_id]",
    "roof_faces": "items = roof planes {building_id, index, normal, d, slope_deg, outline}; points = roof points "
                  "[x, y, z, building_id]",
}

_KITCHEN = r"kitchen|k(ue|ü)che|counter|cabinet|sink|sp(ue|ü)le|stove|herd|oven|ofen|fridge|k(ue|ü)hl|dishwasher"
_BAR = r"\bbar\b|bar_|tresen|theke|island|insel|stool|hocker"
_TALL = r"wardrobe|schrank|closet|shelf|regal|bookcase|cabinet|locker|kasten"
_DESK = r"desk|schreibtisch|table|tisch|monitor|screen|bildschirm|tv|computer|pc"

SLOTS: dict[str, Slot] = {slot.name: slot for slot in (
    # ------------------------------------------------------------------------------------------------ indoor ops
    Slot("kitchen_run", "indoor", OPS, "Kitchen run",
         "Make the kitchen run one continuous, wall-aligned block of counter / cabinet modules with the measured depth "
         "and top height; fill gaps between modules that the points show, never across a door.",
         types=("furniture",), labels=_KITCHEN, context_types=("wall", "door", "window", "room"),
         ops=("add_furniture", "move_furniture", "resize_furniture", "rotate_furniture", "set_furniture_z",
              "set_furniture_class", "delete_furniture"),
         params={"min_points": 20, "gap_max_m": 0.6, "wall_snap_m": 0.12}, cluster_hint=_KITCHEN),
    Slot("bar", "indoor", OPS, "Bar / counter island",
         "Model a bar or kitchen island as one free-standing block with the measured outline and height; stools are "
         "separate objects.",
         types=("furniture",), labels=_BAR, context_types=("wall", "room"),
         ops=("add_furniture", "move_furniture", "resize_furniture", "rotate_furniture", "set_furniture_z",
              "set_furniture_class", "delete_furniture"),
         params={"min_points": 20}, cluster_hint=_BAR),
    Slot("wall_behind_occluder", "indoor", OPS, "Wall behind an occluder",
         "Continue a wall behind tall furniture (wardrobe, shelf) along its axis where the points of the furniture "
         "hide it; never move the furniture into the wall.",
         types=("wall", "furniture"), labels=r"wall|" + _TALL, context_types=("room", "door", "window"),
         ops=("extend_wall", "add_wall", "move_wall", "merge_walls", "move_furniture", "resize_furniture"),
         params={"min_points": 20, "max_extend_m": 3.0, "axis_tolerance_m": 0.08}, cluster_hint=_TALL),
    Slot("desk_under_monitor", "indoor", OPS, "Desk under a monitor",
         "Model the desk under monitors / screens with its measured top height and outline; a monitor stands on the "
         "desk, not on the floor.",
         types=("furniture",), labels=_DESK, context_types=("wall", "room"),
         ops=("add_furniture", "move_furniture", "resize_furniture", "rotate_furniture", "set_furniture_z",
              "set_furniture_class"),
         params={"min_points": 20, "desk_top_m": [0.68, 0.8]}, cluster_hint=_DESK),
    Slot("ceiling", "indoor", OPS, "Ceiling",
         "Set the room ceiling height from the ceiling points, remove wrong slopes, follow the room outline.",
         types=("room",), context_types=("wall", "ceiling"),
         ops=("set_room_heights", "set_room_polygon", "move_ceiling_object", "resize_ceiling_object",
              "set_ceiling_object_height"),
         params={"min_points": 50, "ceiling_tolerance_m": 0.04}),
    # ----------------------------------------------------------------------------------------------- outdoor ops
    Slot("facade_windows", "outdoor", OPS, "Facade windows",
         "Place the windows the facade points and 3D lines show on the facade, aligned in rows and columns; no "
         "duplicates of existing windows.",
         types=("building", "window", "opening"), context_types=("wall", "facade"),
         ops=("add_window", "set_building"),
         params={"min_points": 15, "row_tolerance_m": 0.15}, cluster_hint=r"window|fenster"),
    Slot("fence_continuity", "outdoor", OPS, "Fence continuity",
         "Close gaps in a fence line that the points continue (occluded by vehicles / vegetation), merge collinear "
         "pieces, keep the measured height.",
         types=("fence", "site_wall"), context_types=("building", "pavement"),
         ops=("close_fence_gap", "merge_fences", "move_fence_vertex", "offset_fence", "set_fence", "set_fence_base"),
         params={"min_points": 10, "gap_max_m": 4.0}, cluster_hint=r"fence|zaun"),
    # ------------------------------------------------------------------------------------------ outdoor plugins
    Slot("facade_plane", "outdoor", PLUGIN, "Facade plane",
         "Fit the facade planes of a building to the facade points (vertical, robust to balconies and vegetation).",
         step="buildings", params={"band_m": 0.5, "inlier_m": 0.05, "max_shift_m": 1.0, "max_turn_deg": 15.0}),
    Slot("roof_faces", "outdoor", PLUGIN, "Roof faces",
         "Fit the roof planes of a building to the roof points (split / merge faces, slopes).",
         step="buildings", params={"inlier_m": 0.08, "max_shift_m": 1.5}),
    Slot("pavement_boundary", "outdoor", PLUGIN, "Pavement boundary",
         "Fit the pavement polygon boundaries to the classified ground points and the curbs.",
         step="pavement", params={"max_area_change": 0.5}),
)}


def slot(name: str) -> Slot | None:
    return SLOTS.get(str(name or ""))


def slots_for(kind: str, output: str | None = None, step: str | None = None) -> list[Slot]:
    """Slots of a review kind (optionally of one output kind / one reconstruction step), in registry order."""
    return [item for item in SLOTS.values() if item.kind == kind and (output is None or item.output == output)
            and (step is None or item.step == step)]


# ------------------------------------------------------------------------------------------------- plugin result
@dataclass
class PluginResult:
    """What a plugin version returns: ``replace`` = new geometry per item (slot specific keys, see below),
    ``notes`` = one free text line.

    * ``pavement_boundary``: ``{"id": <pavement id>, "ring": [[x, y], ...]}``
    * ``facade_plane``: ``{"building_id": int, "index": int, "normal": [nx, ny, nz], "d": float}``
    * ``roof_faces``: ``{"building_id": int, "index": int, "normal": [nx, ny, nz], "d": float}``
    """

    replace: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""

    @classmethod
    def from_json(cls, value: Any, slot_name: str) -> tuple["PluginResult", list[str]]:
        """A validated result (bad rows dropped, with a warning each); never raises."""
        warnings: list[str] = []
        if isinstance(value, list):
            value = {"replace": value}
        if not isinstance(value, dict):
            return cls(), ["the plugin returned no {replace, notes} object"]
        rows = value.get("replace") if isinstance(value.get("replace"), list) else []
        clean: list[dict[str, Any]] = []
        for index, row in enumerate(rows[:500]):
            item, why = _plugin_row(row, slot_name)
            if item is None:
                warnings.append(f"replace[{index}]: {why}")
            else:
                clean.append(item)
        return cls(clean, str(value.get("notes") or "")[:300]), warnings[:20]


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _plugin_row(row: Any, slot_name: str) -> tuple[dict[str, Any] | None, str]:
    if not isinstance(row, dict):
        return None, "not an object"
    if slot_name == "pavement_boundary":
        ring = row.get("ring")
        if not isinstance(ring, list) or len(ring) < 3:
            return None, "needs a ring of >= 3 points"
        points = []
        for point in ring[:2000]:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                return None, "ring points must be [x, y]"
            x, y = _finite(point[0]), _finite(point[1])
            if x is None or y is None:
                return None, "ring coordinates must be finite numbers"
            points.append([x, y])
        if row.get("id") in (None, ""):
            return None, "needs the pavement id"
        return {"id": row["id"], "ring": points}, ""
    if slot_name in ("facade_plane", "roof_faces"):
        normal = row.get("normal")
        d = _finite(row.get("d"))
        if not isinstance(normal, (list, tuple)) or len(normal) != 3 or d is None:
            return None, "needs normal [nx, ny, nz] and d"
        values = [_finite(item) for item in normal]
        if any(item is None for item in values):
            return None, "normal must be finite numbers"
        length = math.sqrt(sum(item * item for item in values))  # type: ignore[operator]
        if length < 1e-6:
            return None, "normal has zero length"
        try:
            building, index = int(row.get("building_id")), int(row.get("index"))
        except (TypeError, ValueError):
            return None, "needs building_id and index"
        return {"building_id": building, "index": index, "normal": [item / length for item in values],  # type: ignore[operator]
                "d": d / length}, ""
    return None, f"unknown plugin slot {slot_name}"


# ------------------------------------------------------------------------------------- cheap evidence evaluators
def _point_rows(evidence: dict[str, Any], key: str = "points") -> list[list[float]]:
    rows = evidence.get(key) or []
    return [row for row in rows if isinstance(row, (list, tuple)) and len(row) >= 2]


def ops_evidence_score(evidence: dict[str, Any], ops: list[dict[str, Any]]) -> dict[str, float]:
    """A cheap proxy of an ops result on cached evidence (the hold-out fast path; no project, no scorecard).

    ``support``: for every op on a known element, the share of that element's evidence points that lie inside the
    geometry the op sets (outline / box / centre + size) or 1 for a known target without geometry; ``invalid``: ops on
    unknown targets.  ``score = support - invalid``.  A no-op scores 0."""
    known: dict[str, dict[str, Any]] = {}
    for element in list(evidence.get("focus") or []) + list(evidence.get("neighbours") or []):
        if isinstance(element, dict) and element.get("id") is not None:
            known[str(element["id"])] = element
    support = invalid = 0.0
    for op in ops or []:
        if not isinstance(op, dict):
            invalid += 1
            continue
        target = op.get("target")
        params = op.get("params") if isinstance(op.get("params"), dict) else {}
        element = known.get(str(target)) if target not in (None, "") else None
        if target not in (None, "") and element is None:
            invalid += 1
            continue
        points = [row for row in (element or {}).get("points") or [] if isinstance(row, (list, tuple)) and len(row) >= 2]
        polygon = _op_polygon(params)
        if polygon is None or not points:
            support += 1.0 if element is not None else 0.5
            continue
        try:
            from shapely.geometry import Point

            inside = sum(1 for row in points if polygon.covers(Point(float(row[0]), float(row[1]))))
        except Exception:  # noqa: BLE001 - a broken geometry counts as unsupported
            inside = 0
        support += inside / max(1, len(points))
    return {"support": round(support, 4), "invalid": invalid, "score": round(support - invalid, 4)}


def _op_polygon(params: dict[str, Any]) -> Any:
    try:
        from shapely.geometry import Polygon, box

        ring = params.get("outline") or params.get("polygon")
        if isinstance(ring, list) and len(ring) >= 3:
            polygon = Polygon([(float(p[0]), float(p[1])) for p in ring])
            return polygon if polygon.is_valid else polygon.buffer(0)
        bounds = params.get("box")
        if isinstance(bounds, dict) and "x" in bounds and "y" in bounds:
            return box(float(bounds["x"][0]), float(bounds["y"][0]), float(bounds["x"][1]), float(bounds["y"][1]))
        centre = params.get("center") or params.get("centre")
        if isinstance(centre, (list, tuple)) and len(centre) >= 2:
            width = float(params.get("width_m") or params.get("length_m") or 0.5)
            depth = float(params.get("depth_m") or params.get("width_m") or 0.5)
            cx, cy = float(centre[0]), float(centre[1])
            return box(cx - width / 2, cy - depth / 2, cx + width / 2, cy + depth / 2)
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    return None


def plugin_evidence_score(evidence: dict[str, Any], result: PluginResult, slot_name: str) -> dict[str, float]:
    """The point-based evaluator of a plugin slot: ``score`` (higher = better) of the geometry after applying
    ``result`` to the evidence items, plus ``hygiene`` (1 = every replacement is plausible) and ``realism``.

    pavement_boundary: area-weighted F1 of the polygons against the classified points of their kind;
    facade_plane / roof_faces: share of the band points within ``inlier_m`` of their plane."""
    items = [dict(item) for item in evidence.get("items") or [] if isinstance(item, dict)]
    params = evidence.get("params") or {}
    replaced, implausible = _replace_items(items, result, slot_name, params)
    if slot_name == "pavement_boundary":
        realism = _pavement_f1(items, evidence)
    else:
        realism = _plane_inliers(items, evidence, float(params.get("inlier_m", 0.05)))
    total = max(1, len(result.replace))
    hygiene = 1.0 - implausible / total if result.replace else 1.0
    return {"realism": round(realism, 5), "hygiene": round(hygiene, 5), "replaced": float(replaced),
            "score": round(realism * 100.0 - implausible * 5.0, 5)}


def _replace_items(items: list[dict[str, Any]], result: PluginResult, slot_name: str,
                   params: dict[str, Any]) -> tuple[int, int]:
    """Apply the replacements to the item dicts in place; ``(replaced, implausible)`` (implausible ones are skipped)."""
    replaced = implausible = 0
    for row in result.replace:
        if slot_name == "pavement_boundary":
            match = next((item for item in items if str(item.get("id")) == str(row["id"])), None)
            if match is None:
                implausible += 1
                continue
            ok = plausible_ring(match.get("ring") or [], row["ring"], float(params.get("max_area_change", 0.5)))
            if not ok:
                implausible += 1
                continue
            match["ring"] = row["ring"]
        else:
            match = next((item for item in items if int(item.get("building_id", -9)) == row["building_id"]
                          and int(item.get("index", -9)) == row["index"]), None)
            if match is None:
                implausible += 1
                continue
            if not plausible_plane(match, row, slot_name, params):
                implausible += 1
                continue
            match["normal"], match["d"] = row["normal"], row["d"]
        replaced += 1
    return replaced, implausible


def plausible_ring(old: list[Any], new: list[Any], max_change: float) -> bool:
    try:
        from shapely.geometry import Polygon

        before, after = Polygon(old), Polygon(new)
        if not after.is_valid or after.area <= 0:
            return False
        if before.area > 0 and abs(after.area - before.area) / before.area > max_change:
            return False
        return before.area <= 0 or before.intersects(after)
    except Exception:  # noqa: BLE001
        return False


def plausible_plane(old: dict[str, Any], new: dict[str, Any], slot_name: str, params: dict[str, Any]) -> bool:
    try:
        n0 = [float(v) for v in old.get("normal") or [0, 0, 1]]
        n1 = [float(v) for v in new["normal"]]
        cos = max(-1.0, min(1.0, sum(a * b for a, b in zip(n0, n1))))
        turn = math.degrees(math.acos(abs(cos)))
        shift = abs(float(new["d"]) - float(old.get("d") or 0.0) * (1.0 if cos >= 0 else -1.0))
    except (TypeError, ValueError, KeyError):
        return False
    if slot_name == "facade_plane":
        if abs(n1[2]) > 0.2:  # a facade stays vertical
            return False
        return turn <= float(params.get("max_turn_deg", 15.0)) and shift <= float(params.get("max_shift_m", 1.0))
    if n1[2] < 0.1 and n1[2] > -0.1:  # a roof face is not vertical
        return False
    return shift <= float(params.get("max_shift_m", 1.5))


def _pavement_f1(items: list[dict[str, Any]], evidence: dict[str, Any]) -> float:
    try:
        from shapely.geometry import Point, Polygon
        from shapely.prepared import prep
    except Exception:  # noqa: BLE001
        return 0.0
    kinds = list(evidence.get("kinds") or [])
    points = _point_rows(evidence)
    total_area = weighted = 0.0
    for item in items:
        try:
            polygon = Polygon(item.get("ring") or [])
            if not polygon.is_valid:
                polygon = polygon.buffer(0)
        except Exception:  # noqa: BLE001
            continue
        if polygon.is_empty:
            continue
        kind_index = kinds.index(item.get("kind")) if item.get("kind") in kinds else -2
        x0, y0, x1, y1 = polygon.bounds
        prepared = prep(polygon)
        tp = fp = fn = 0
        for row in points:
            x, y = float(row[0]), float(row[1])
            if x < x0 - 1.0 or x > x1 + 1.0 or y < y0 - 1.0 or y > y1 + 1.0:
                continue
            same = len(row) > 2 and int(row[2]) == kind_index
            inside = prepared.covers(Point(x, y))
            if inside and same:
                tp += 1
            elif inside:
                fp += 1
            elif same:
                fn += 1
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        weighted += f1 * polygon.area
        total_area += polygon.area
    return weighted / total_area if total_area > 0 else 0.0


def _plane_inliers(items: list[dict[str, Any]], evidence: dict[str, Any], inlier_m: float) -> float:
    import numpy as np

    rows = _point_rows(evidence)
    if not rows or not items:
        return 0.0
    data = np.asarray([row[:4] if len(row) >= 4 else [*row[:3], -1] for row in rows if len(row) >= 3], dtype=float)
    if not len(data):
        return 0.0
    shares = []
    for item in items:
        normal = np.asarray(item.get("normal") or [0, 0, 1], dtype=float)
        d = float(item.get("d") or 0.0)
        mine = data[data[:, 3] == float(item.get("building_id", -1))] if data.shape[1] > 3 else data
        if not len(mine):
            continue
        distance = np.abs(mine[:, :3] @ normal + d)
        band = distance < max(inlier_m * 10.0, 0.3)
        if not band.any():
            shares.append(0.0)
            continue
        shares.append(float((distance[band] < inlier_m).sum()) / float(band.sum()))
    return float(sum(shares) / len(shares)) if shares else 0.0


EVALUATORS: dict[str, Callable[..., dict[str, float]]] = {
    OPS: ops_evidence_score,
    PLUGIN: plugin_evidence_score,
}


__all__ = ["OPS", "PLUGIN", "PluginResult", "SLOTS", "Slot", "TEMPLATE_OPS", "TEMPLATE_PLUGIN", "V0", "V0_CODE",
           "ops_evidence_score", "plausible_plane", "plausible_ring", "plugin_evidence_score", "slot", "slots_for"]
