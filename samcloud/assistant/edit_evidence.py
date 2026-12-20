# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""What an edit of the automatic review rests on: ``evidence`` = ``photo`` | ``points`` | ``mixed`` per edit op.

Every edit op the review applies gets three fields (:class:`samcloud.assistant.edits.EditOp`), stored with the op in
``edits.json`` and counted in the review report (``edits_by_evidence``, ``edits_photo_verified``):

* ``evidence_source`` says where the label comes from, and only ``tool`` is proof:

  - ``tool``: SAMcloud itself measured it in the photos.  Either the op carries a stored photo measurement
    (``fit_furniture_from_photos``, ``refit_wall_from_photos``, ``add_opening`` with an ``evidence_id``: the server
    keeps the measurement in ``_evidence``), or the model called the read tool ``photo_evidence`` for the op's target
    in this turn and the measurement was consistent (:attr:`samcloud.assistant.tools.ToolContext.photo_tool_views`);
  - ``declared``: the model only passed ``evidence`` with the edit call (a label for the report, nothing more);
  - ``default``: no label, or an unmeasured photo claim for an add, deletion or opening setting -> ``points``.

* ``evidence``: the label (``photo`` / ``mixed`` for a tool-backed photo op, else what the model declared, else
  ``points``).  The reason text of the model is NEVER read for the label or the views.
* ``photo_views``: the consistent views of the photo measurement; only set for ``tool`` evidence.

The score guard accepts an edit on the strength of its photos only with ``tool`` evidence and at least two consistent
views (:func:`is_photo_op`, :func:`photo_element_views`).  Pure functions.
"""

from __future__ import annotations

from typing import Any, Iterable

from samcloud.assistant.edits import EVIDENCE_KINDS

PHOTO_OPS = frozenset({"fit_furniture_from_photos", "refit_wall_from_photos"})
SOURCES = ("tool", "declared", "default")
MIN_PHOTO_VIEWS = 2


def views_of(value: Any) -> int | None:
    """Consistent views of a photo measurement (``views`` is a list of views or a count); None when unknown."""
    if not isinstance(value, dict):
        return None
    views = value.get("views")
    if isinstance(views, (list, tuple)):
        return len(views)
    try:
        return int(views) if views is not None else None
    except (TypeError, ValueError):
        return None


def classify(op_name: str, params: dict[str, Any] | None = None, declared: Any = None,
             tool_views: int | None = None) -> tuple[str, int | None, str]:
    """(``evidence``, ``photo_views``, ``evidence_source``) of one applied op (see the module doc).

    ``tool_views``: consistent views of a ``photo_evidence`` measurement the model made for the op's target in this
    turn (None = none)."""
    params = dict(params or {})
    label = str(declared or "").strip().lower()
    label = label if label in EVIDENCE_KINDS else ""
    stored = params.get("_evidence")
    if isinstance(stored, dict):  # a photo op: the server measured and stored it
        views = views_of(stored)
        return ("mixed" if label == "mixed" else "photo"), (views if views is not None else tool_views), "tool"
    if label in ("photo", "mixed"):
        if tool_views is not None and int(tool_views) > 0:
            return label, int(tool_views), "tool"
        if op_name.startswith(("delete_", "add_", "set_opening")):
            return "points", None, "default"
    if label:
        return label, None, "declared"
    return "points", None, "default"


def stamp(ops: Iterable[Any], declared: Any = None, tool_views: dict[str, int] | None = None) -> None:
    """Set ``evidence`` / ``photo_views`` / ``evidence_source`` on the ops one tool call added."""
    tool_views = dict(tool_views or {})
    for op in ops or []:
        if not hasattr(op, "evidence"):
            continue
        target = getattr(op, "target", None)
        params = dict(getattr(op, "params", None) or {})
        measured = tool_views.get(str(target)) if target not in (None, "") else None
        if measured is None:  # An add without target (custom element) uses the measurement of what it created
            created = [tool_views[str(item)] for item in params.get("_created_ids") or [] if str(item) in tool_views]
            measured = max(created) if created else None
        label = declared
        if label in (None, "") and getattr(op, "evidence_source", None) == "declared":
            label = getattr(op, "evidence", None)  # Declared inside the op's params (attempt variant, script)
        evidence, views, source = classify(str(getattr(op, "op", "")), params, label, measured)
        op.evidence = evidence
        op.photo_views = views
        op.evidence_source = source


def op_elements(op: dict[str, Any]) -> set[str]:
    """Target and created element ids of a stored op dict."""
    ids: set[str] = set()
    if not isinstance(op, dict):
        return ids
    if op.get("target") not in (None, ""):
        ids.add(str(op["target"]))
    for created in (op.get("params") or {}).get("_created_ids") or []:
        ids.add(str(created))
    return ids


def op_views(op: dict[str, Any]) -> int:
    """Consistent photo views of a stored op that a photo TOOL measured (0 for declared / default evidence)."""
    if not isinstance(op, dict) or str(op.get("evidence_source") or "") != "tool":
        return 0
    if str(op.get("evidence") or "") not in ("photo", "mixed"):
        return 0
    try:
        return int(op.get("photo_views") or 0)
    except (TypeError, ValueError):
        return 0


def is_photo_op(op: dict[str, Any], min_views: int = MIN_PHOTO_VIEWS) -> bool:
    """A stored op that rests on a photo tool measurement with at least ``min_views`` consistent views."""
    return op_views(op) >= max(1, int(min_views))


def photo_element_views(records: Iterable[dict[str, Any]], min_views: int = MIN_PHOTO_VIEWS) -> dict[str, int]:
    """{element: consistent views} of the elements tool-backed photo ops (:func:`is_photo_op`) changed or added."""
    found: dict[str, int] = {}
    for record in records or []:
        for op in (record or {}).get("ops") or []:
            if is_photo_op(op, min_views):
                for element_id in op_elements(op):
                    found[element_id] = max(found.get(element_id, 0), op_views(op))
    return found


def photo_op_elements(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """{element: {ops, evidence, source, views}} of every element a ``photo`` / ``mixed`` op of ``records`` changed or
    added, whatever its source (the score guard's photo ledger: each one is accepted, vetoed or 'not checked').
    ``source`` is ``tool`` when one of its ops a photo tool measured (``views`` = the most consistent views of those),
    else the source of its first op."""
    found: dict[str, dict[str, Any]] = {}
    for record in records or []:
        for op in (record or {}).get("ops") or []:
            if not isinstance(op, dict) or str(op.get("evidence") or "") not in ("photo", "mixed"):
                continue
            source = str(op.get("evidence_source") or "default")
            for element_id in sorted(op_elements(op)):
                entry = found.setdefault(element_id, {"ops": [], "evidence": "photo", "source": source, "views": 0})
                name = str(op.get("op") or "")
                if name not in entry["ops"]:
                    entry["ops"].append(name)
                if str(op.get("evidence")) == "mixed":
                    entry["evidence"] = "mixed"
                if source == "tool":
                    entry["source"] = "tool"
                    entry["views"] = max(int(entry["views"]), op_views(op))
    return found


def photo_elements(records: Iterable[dict[str, Any]], min_views: int = MIN_PHOTO_VIEWS) -> set[str]:
    """The elements tool-backed photo ops of ``records`` changed or added."""
    return set(photo_element_views(records, min_views))


def added_elements(records: Iterable[dict[str, Any]]) -> set[str]:
    """The elements ``records`` added (their changes ``added``), plus the buildings a ``rebuild_building`` commit
    replaced by a new model (change note containing ``rebuilt (``): like a new element it is not perfect at once, so the score
    guard's ``added_soft_drop`` tolerance applies to it (no rebuild of a drone test project with control points survived a small mean drop)."""
    ids: set[str] = set()
    for record in records or []:
        for change in (record or {}).get("changes") or []:
            if not isinstance(change, dict) or not change.get("element_id"):
                continue
            if change.get("change") == "added" or (change.get("kind") == "building" and "rebuilt (" in str(change.get("note") or "")):
                ids.add(str(change["element_id"]))
        for op in (record or {}).get("ops") or []:
            for created in ((op or {}).get("params") or {}).get("_created_ids") or []:
                ids.add(str(created))
    return ids


def record_stats(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """``applied_batches`` (history records), ``applied_ops`` (their ops), ``edits_by_evidence`` (ops per label;
    ``unknown`` = an op stored without it) and ``edits_photo_verified`` (photo / mixed ops a photo tool measured)."""
    counts = {kind: 0 for kind in EVIDENCE_KINDS}
    batches = ops = verified = 0
    for record in records or []:
        batches += 1
        for op in (record or {}).get("ops") or []:
            ops += 1
            kind = str((op or {}).get("evidence") or "unknown")
            counts[kind] = counts.get(kind, 0) + 1
            verified += 1 if op_views(op) > 0 else 0
    if not counts.get("unknown"):
        counts.pop("unknown", None)
    return {"applied_batches": batches, "applied_ops": ops, "edits_by_evidence": counts,
            "edits_photo_verified": verified}


__all__ = ["MIN_PHOTO_VIEWS", "PHOTO_OPS", "SOURCES", "added_elements", "classify", "is_photo_op", "op_elements",
           "op_views", "photo_element_views", "photo_elements", "photo_op_elements", "record_stats", "stamp", "views_of"]
