# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Evidence packages of the expert-script slots (P3): what one version of an ``ops`` slot gets as ``evidence``.

This replaces the thin review snapshot (``review_learning.build_snapshot``: 40 unclassified points per element) for the
tournament.  Per slot, for its focus elements (:meth:`samcloud.assistant.scripts.slots.Slot.selects`):

* the element row (id, type, label, main dimensions), its outline ring, z range and axis;
* a local slice of the classified points around it: ``[x, y, z, class code, instance id]`` (indoor z = height above
  the storey floor; outdoor local metres), the class histogram and the point instances with their labels;
* the measured 3D lines near it (``[x0, y0, z0, x1, y1, z1, views]``);
* the realism / hygiene hotspots of the scorecard that blame it (check id, group, score, details);

plus the neighbours of the slot's context types (rows + outlines, no points), the unmodelled point clusters in the
slot's area, the scorecard headlines (``measures``) and the slot's parameters.  Plain JSON, rounded, size-capped
(``scripts_evidence_max_kb``: points are thinned first, then lines, then neighbour outlines).  No file paths, no
project name.  Nothing here raises: a missing source (no cloud, no lines, no clusters) only leaves its key empty.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

import numpy as np

from samcloud.assistant.scripts.slots import OPS, Slot, slots_for

LOGGER = logging.getLogger(__name__)

MAX_FOCUS = 40
MAX_NEIGHBOURS = 80
POINTS_PER_ELEMENT = (400, 160, 60, 0)
MAX_LINES = 40
MAX_CLUSTERS = 20
MARGIN_M = 0.4


def _r(value: Any, digits: int = 3) -> Any:
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _ring(ring: Any, limit: int = 64) -> list[list[float]]:
    try:
        points = np.asarray(ring, dtype=float).reshape(-1, 2) if ring is not None and len(ring) else np.zeros((0, 2))
    except (TypeError, ValueError):
        points = np.zeros((0, 2))
    if len(points) > limit:
        points = points[np.linspace(0, len(points) - 1, limit).astype(int)]
    return [[_r(x), _r(y)] for x, y in points]


def _bounds(ring: list[list[float]], margin: float) -> tuple[float, float, float, float] | None:
    if not ring:
        return None
    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
    return min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin


class EvidenceBuilder:
    """Builds the evidence packages of every ops slot of one project / scope / model (one adapter, shared caches)."""

    def __init__(self, project: Any, scope: str, kind: str, domain: Any, model: Any, *, card: Any = None,
                 cloud_loader: Callable[[], Any] | None = None, max_kb: int = 512,
                 log: Callable[[str], None] | None = None) -> None:
        self.project, self.scope, self.kind = project, str(scope), str(kind)
        self.domain, self.model, self.card = domain, model, card
        self.max_chars = max(16, int(max_kb)) * 1024
        self.log = log or (lambda _text: None)
        self._adapter: Any = None
        self._rows: list[dict[str, Any]] | None = None
        self._lines: Any = None
        self._lines_loaded = False
        self._clusters: list[dict[str, Any]] | None = None
        self._cloud_loader = cloud_loader

    # ------------------------------------------------------------------------------------------------ sources
    @property
    def adapter(self) -> Any:
        if self._adapter is None:
            try:
                from samcloud.assistant.dossier.adapters import adapter_for

                loader = self._cloud_loader
                if loader is None and self.domain is not None:
                    try:
                        loader = self.domain.cloud_loader(self.model)
                    except Exception:  # noqa: BLE001
                        loader = None
                self._adapter = adapter_for(self.project, self.scope, self.kind, self.model, cloud_loader=loader)
            except Exception as error:  # noqa: BLE001 - evidence without points / lines still has the rows
                LOGGER.info("slot evidence: no adapter (%s)", type(error).__name__)
                self._adapter = False
        return self._adapter or None

    def rows(self) -> list[dict[str, Any]]:
        if self._rows is None:
            try:
                self._rows = [dict(row) for row in self.domain.element_list(model=self.model)
                              if isinstance(row, dict) and row.get("id") is not None]
            except Exception as error:  # noqa: BLE001
                LOGGER.info("slot evidence: no element list (%s)", type(error).__name__)
                self._rows = []
        return self._rows

    def _item(self, element_id: str) -> Any:
        adapter = self.adapter
        if adapter is None:
            return None
        try:
            return adapter.item(element_id)
        except Exception:  # noqa: BLE001
            return None

    def _outline(self, row: dict[str, Any]) -> list[list[float]]:
        item = self._item(str(row["id"]))
        if item is not None and getattr(item, "ring", None) is not None and len(item.ring):
            return _ring(item.ring)
        element_type = str(row.get("type") or row.get("kind") or "")
        base_kind = "opening" if element_type in ("door", "window", "passage") else element_type
        try:
            rings = self.domain.outline({"type": "element", "id": str(row["id"]), "kind": base_kind}, self.model)
        except Exception:  # noqa: BLE001
            rings = []
        return _ring(rings[0]) if rings else []

    def lines(self) -> Any:
        if not self._lines_loaded:
            self._lines_loaded = True
            adapter = self.adapter
            try:
                self._lines = adapter.lines() if adapter is not None else None
            except Exception as error:  # noqa: BLE001
                LOGGER.info("slot evidence: no 3D lines (%s)", type(error).__name__)
                self._lines = None
        return self._lines

    def clusters(self) -> list[dict[str, Any]]:
        if self._clusters is None:
            self._clusters = []
            adapter = self.adapter
            if adapter is not None:
                try:
                    from samcloud.assistant.dossier.clusters import public_row, unmodelled_clusters

                    self._clusters = [public_row(row) for row in unmodelled_clusters(adapter)]
                except Exception as error:  # noqa: BLE001
                    LOGGER.info("slot evidence: no clusters (%s)", type(error).__name__)
        return self._clusters

    def hotspots(self) -> dict[str, list[dict[str, Any]]]:
        """``{element id: [{"check", "group", "score", "details"}]}`` of every scorecard check below 1 that blames it."""
        out: dict[str, list[dict[str, Any]]] = {}
        if self.card is None:
            return out
        try:
            from samcloud.assistant.quality.specs import group_of
        except Exception:  # noqa: BLE001
            def group_of(_check_id: str) -> str:  # type: ignore[misc]
                return ""
        for check in list(getattr(self.card, "checks", None) or []):
            score = float(getattr(check, "score", 1.0) or 0.0)
            if score >= 0.999:
                continue
            check_id = str(getattr(check, "id", ""))
            entry = {"check": check_id, "group": group_of(check_id), "score": round(score, 3),
                     "details": str(getattr(check, "details", "") or "")[:160]}
            for element_id in getattr(check, "element_ids", None) or []:
                out.setdefault(str(element_id), []).append(entry)
        return out

    def measures(self) -> dict[str, Any]:
        card = self.card
        if card is None:
            return {}
        failing = []
        try:
            failing = [str(getattr(check, "id", "")) for check in card.failing()][:20]
        except Exception:  # noqa: BLE001
            pass
        return {"score": _r(getattr(card, "score", None), 2), "realism": _r(getattr(card, "realism", None), 2),
                "hygiene": _r(getattr(card, "hygiene", None), 2), "failing": failing}

    # ---------------------------------------------------------------------------------------------- points
    def _points(self, ring: list[list[float]], z: Any, per_element: int) -> dict[str, Any]:
        adapter = self.adapter
        bounds = _bounds(ring, MARGIN_M)
        if adapter is None or bounds is None or per_element <= 0:
            return {}
        x0, x1, y0, y1 = bounds
        try:
            cloud = adapter.cloud
            if cloud is None:
                return {}
            if hasattr(cloud, "select") and hasattr(cloud, "instance") and self.kind == "indoor":
                indices = cloud.select({"x": [x0, x1], "y": [y0, y1]})
                xyz = cloud.xyz_m(indices)
                codes = np.asarray(cloud.cls[indices], dtype=np.int64)
                instances = np.asarray(cloud.instance[indices], dtype=np.int64)
            else:
                xyz, codes = adapter.points(x0, x1, y0, y1)
                xyz, codes = np.asarray(xyz, dtype=float), np.asarray(codes, dtype=np.int64)
                instances = np.zeros(len(codes), dtype=np.int64)
        except Exception as error:  # noqa: BLE001
            LOGGER.debug("slot evidence: points failed (%s)", type(error).__name__)
            return {}
        if not len(xyz):
            return {"points": [], "classes": {}}
        names = {}
        histogram: dict[str, int] = {}
        found, counts = np.unique(codes, return_counts=True)
        for code, count in zip(found, counts):
            try:
                names[int(code)] = str(adapter.class_name(int(code)))
            except Exception:  # noqa: BLE001
                names[int(code)] = f"class {int(code)}"
            histogram[names[int(code)]] = int(count)
        keep = np.arange(len(xyz)) if len(xyz) <= per_element else np.linspace(0, len(xyz) - 1, per_element).astype(int)
        rows = [[_r(xyz[i, 0]), _r(xyz[i, 1]), _r(xyz[i, 2]), int(codes[i]), int(instances[i])] for i in keep]
        out: dict[str, Any] = {"points": rows, "classes": histogram, "point_count": int(len(xyz)), "class_names": names}
        labels = {}
        if self.kind == "indoor" and instances.any():
            ids, sizes = np.unique(instances[instances > 0], return_counts=True)
            for identifier, size in sorted(zip(ids, sizes), key=lambda pair: -pair[1])[:8]:
                label = ""
                try:
                    label = str(cloud.instance_label(int(identifier)))
                except Exception:  # noqa: BLE001
                    pass
                labels[str(int(identifier))] = {"label": label, "points": int(size)}
        if labels:
            out["instances"] = labels
        return out

    def _near_lines(self, ring: list[list[float]]) -> list[list[float]]:
        lines = self.lines()
        bounds = _bounds(ring, MARGIN_M)
        if not lines or bounds is None:
            return []
        try:
            endpoints = np.asarray(lines["endpoints"], dtype=float)
            views = np.asarray(lines.get("n_views", np.zeros(len(endpoints))), dtype=float)
        except Exception:  # noqa: BLE001
            return []
        x0, x1, y0, y1 = bounds
        mid = endpoints.mean(axis=1)
        mask = (mid[:, 0] >= x0) & (mid[:, 0] <= x1) & (mid[:, 1] >= y0) & (mid[:, 1] <= y1)
        chosen = np.flatnonzero(mask)
        if len(chosen) > MAX_LINES:
            lengths = np.linalg.norm(endpoints[chosen, 1] - endpoints[chosen, 0], axis=1)
            chosen = chosen[np.argsort(-lengths)[:MAX_LINES]]
        return [[*(_r(v) for v in endpoints[i, 0]), *(_r(v) for v in endpoints[i, 1]), int(views[i]) if i < len(views) else 0]
                for i in chosen]

    # ------------------------------------------------------------------------------------------------- build
    def _compact(self, row: dict[str, Any]) -> dict[str, Any]:
        try:
            from samcloud.assistant.tools import compact

            return compact({key: value for key, value in row.items() if key not in ("mesh", "evidence")}, digits=3, max_list=12)
        except Exception:  # noqa: BLE001
            return {key: value for key, value in row.items() if isinstance(value, (str, int, float, bool)) or value is None}

    def build(self, slot: Slot) -> dict[str, Any] | None:
        """The evidence package of one ops slot, or None when the slot has no focus element in this model."""
        if slot.output != OPS:
            return None
        rows = self.rows()
        focus_rows = [row for row in rows if slot.selects(row)][:MAX_FOCUS]
        if not focus_rows:
            return None
        hotspots = self.hotspots()
        focus: list[dict[str, Any]] = []
        area: list[list[float]] = []
        class_names: dict[str, str] = {}
        for row in focus_rows:
            item = self._compact(row)
            ring = self._outline(row)
            if ring:
                item["outline"] = ring
                area.extend(ring)
            element = self._item(str(row["id"]))
            if element is not None:
                if getattr(element, "z", None) is not None:
                    item["z"] = [_r(element.z[0]), _r(element.z[1])]
                if getattr(element, "axis", None) is not None and len(element.axis):
                    item["axis"] = _ring(element.axis, 16)
                if getattr(element, "thickness", None):
                    item["thickness_m"] = _r(element.thickness)
            points = self._points(ring, item.get("z"), POINTS_PER_ELEMENT[0])
            for code, name in (points.pop("class_names", {}) or {}).items():
                class_names[str(code)] = name
            item.update(points)
            lines = self._near_lines(ring)
            if lines:
                item["lines"] = lines
            if hotspots.get(str(row["id"])):
                item["hotspots"] = hotspots[str(row["id"])][:6]
            focus.append(item)
        bounds = _bounds(area, 1.0)
        neighbours = []
        focus_ids = {str(row["id"]) for row in focus_rows}
        for row in rows:
            if str(row["id"]) in focus_ids or not slot.in_context(row):
                continue
            ring = self._outline(row)
            if bounds is not None and ring:
                rb = _bounds(ring, 0.0)
                if rb is None or rb[1] < bounds[0] or rb[0] > bounds[1] or rb[3] < bounds[2] or rb[2] > bounds[3]:
                    continue
            item = self._compact(row)
            if ring:
                item["outline"] = ring
            neighbours.append(item)
            if len(neighbours) >= MAX_NEIGHBOURS:
                break
        clusters = []
        for row in self.clusters():
            ring = row.get("ring") or []
            if bounds is not None and ring:
                rb = _bounds(_ring(ring), 0.0)
                if rb is None or rb[1] < bounds[0] or rb[0] > bounds[1] or rb[3] < bounds[2] or rb[2] > bounds[3]:
                    continue
            clusters.append(row)
            if len(clusters) >= MAX_CLUSTERS:
                break
        evidence = {
            "slot": slot.name, "kind": self.kind, "scope": self.scope, "units": "metres",
            "frame": ("x / y local metres, z absolute local metres" if self.kind == "outdoor"
                      else "x / y plan metres, z = height above the storey floor"),
            "task": slot.task, "ops": list(slot.ops), "params": dict(slot.params),
            "point_columns": ["x", "y", "z", "class", "instance"], "line_columns": ["x0", "y0", "z0", "x1", "y1", "z1", "views"],
            "class_names": class_names, "focus": focus, "neighbours": neighbours, "clusters": clusters,
            "measures": self.measures(),
        }
        return self._cap(evidence)

    def _cap(self, evidence: dict[str, Any]) -> dict[str, Any]:
        def size() -> int:
            return len(json.dumps(evidence, ensure_ascii=False, separators=(",", ":"), default=str))

        if size() <= self.max_chars:
            return evidence
        for limit in POINTS_PER_ELEMENT[1:]:
            for item in evidence["focus"]:
                points = item.get("points") or []
                if len(points) > limit:
                    item["points"] = [points[int(i)] for i in np.linspace(0, len(points) - 1, limit).astype(int)] if limit else []
            evidence["note"] = f"points thinned to {limit} per element (evidence size limit)"
            if size() <= self.max_chars:
                return evidence
        for item in evidence["focus"]:
            item.pop("lines", None)
        if size() <= self.max_chars:
            return evidence
        for item in evidence["neighbours"]:
            item.pop("outline", None)
        evidence["clusters"] = evidence["clusters"][:5]
        evidence["note"] = "points, lines and neighbour outlines left out (evidence size limit)"
        while size() > self.max_chars and len(evidence["focus"]) > 1:
            evidence["focus"].pop()
        return evidence


def build_slot_evidence(project: Any, scope: str, kind: str, domain: Any, model: Any, *, card: Any = None,
                        slot_names: list[str] | None = None, max_kb: int = 512, cloud_loader: Any = None
                        ) -> dict[str, dict[str, Any] | None]:
    """``{slot name: evidence or None}`` for every ops slot of ``kind`` (or the named ones).  Never raises."""
    builder = EvidenceBuilder(project, scope, kind, domain, model, card=card, max_kb=max_kb, cloud_loader=cloud_loader)
    out: dict[str, dict[str, Any] | None] = {}
    for slot in slots_for(kind, OPS):
        if slot_names is not None and slot.name not in slot_names:
            continue
        try:
            out[slot.name] = builder.build(slot)
        except Exception as error:  # noqa: BLE001 - one slot failing never stops the others
            LOGGER.warning("slot evidence for %s failed (%s: %s)", slot.name, type(error).__name__, error)
            out[slot.name] = None
    return out


__all__ = ["EvidenceBuilder", "build_slot_evidence"]
