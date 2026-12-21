# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Migration of the old agent-script candidates (``scripts/candidates/<id>``) to the task slots of the tournament.

The old candidates were written for ``run(data, params)`` on the thin review snapshot; they do not fit the slot
contract ``run(evidence)`` and are not executed by the tournament.  :func:`plan_migration` maps each candidate:

* ``reference``: real analysis / fix logic that belongs to a slot -> copied (not moved) to
  ``<scripts>/<slot>/references/<id>.py`` as a read-only reference for the AI, the candidate is marked retired with a
  note "migrated to slot X as reference";
* ``retire``: a measurement dump / probe / listing (or a task without a slot) -> marked retired with a note.

``dry_run=True`` (the default) only reports and changes nothing.  Nothing is ever deleted; candidates stay in their
folder with ``status: retired`` (the old store's rule).
"""

from __future__ import annotations

import json
import re
from typing import Any

from samcloud.assistant.scripts import store

# (regex on name + purpose, slot)
SLOT_RULES: tuple[tuple[str, str | None], ...] = (
    (r"manhole|tree|terrain_offset", None),  # tasks without a slot (checked first: their texts mention pavements)
    (r"window|facade|opening", "facade_windows"),
    (r"fence", "fence_continuity"),
    (r"pavement|curb", "pavement_boundary"),
    (r"building_footprint|footprint_trim|building_outline", "facade_plane"),
    (r"furniture_wall_overlap|wall_gap|occlud", "wall_behind_occluder"),
    (r"kitchen|counter", "kitchen_run"),
    (r"\bbar\b|island", "bar"),
    (r"desk|monitor", "desk_under_monitor"),
    (r"ceiling|room_outline|room_height", "ceiling"),
)
DUMP = re.compile(r"\b(dump|tail|probe|list|listing|inspect\w*|summary|summari[sz]e\w*|snapshot|noop|no-op|print|outlines)\b",
                  re.IGNORECASE)


def _slot_for(text: str, kind: str) -> str | None:
    from samcloud.assistant.scripts.slots import SLOTS

    for pattern, slot_name in SLOT_RULES:
        if re.search(pattern, text, flags=re.IGNORECASE):
            if slot_name is None:
                return None
            if SLOTS[slot_name].kind == kind:
                return slot_name
    return None


def _makes_edits(code: str) -> bool:
    return bool(re.search(r"""["']op["']\s*:""", code or ""))


def plan_migration() -> list[dict[str, Any]]:
    """One row per local candidate: ``{"id", "kind", "status", "purpose", "slot", "action", "note"}`` (no change)."""
    rows = []
    for meta in store.all_metas():
        script_id = str(meta.get("id"))
        kind = str(meta.get("kind") or "")
        text = f"{meta.get('name') or ''} {meta.get('purpose') or ''}"
        slot_name = _slot_for(text, kind)
        code = store.load_code(script_id) or ""
        name_words = str(meta.get("name") or "").replace("_", " ")
        dump = DUMP.search(name_words) is not None or (
            DUMP.search(str(meta.get("purpose") or "")) is not None and not _makes_edits(code))
        if meta.get("status") == store.STATUS_RETIRED:
            action, note = "keep", "already retired"
        elif slot_name and not dump:
            action, note = "reference", f"migrated to slot {slot_name} as reference (old contract run(data, params))"
        elif slot_name:
            action, note = "retire", f"measurement dump (slot hint {slot_name}): retired by the P3 migration"
        else:
            action, note = "retire", "no task slot fits: retired by the P3 migration"
        rows.append({"id": script_id, "kind": kind, "status": meta.get("status"), "runs": len(meta.get("runs") or []),
                     "purpose": str(meta.get("purpose") or "")[:120], "slot": slot_name, "action": action, "note": note,
                     "makes_edits": _makes_edits(code)})
    return rows


def migrate(*, dry_run: bool = True) -> dict[str, Any]:
    """Apply (or with ``dry_run`` only report) :func:`plan_migration`."""
    from samcloud.assistant.scripts.library import slot_dir

    rows = plan_migration()
    if not dry_run:
        for row in rows:
            if row["action"] == "reference":
                code = store.load_code(row["id"]) or ""
                target = slot_dir(row["slot"]) / "references" / f"{row['id']}.py"
                store._write_text(target, code)
                meta = store.load_meta(row["id"]) or {}
                store._write_text(target.with_suffix(".json"), json.dumps(
                    {"id": row["id"], "purpose": meta.get("purpose"), "kind": row["kind"], "note": row["note"]},
                    ensure_ascii=False, indent=2) + "\n")
            if row["action"] in ("reference", "retire"):
                store.mark_retired(row["id"], row["note"])
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["action"]] = counts.get(row["action"], 0) + 1
    by_slot: dict[str, list[str]] = {}
    for row in rows:
        if row["action"] == "reference":
            by_slot.setdefault(str(row["slot"]), []).append(row["id"])
    return {"dry_run": dry_run, "candidates": len(rows), "counts": counts, "references_by_slot": by_slot, "rows": rows}


def dry_run_report() -> dict[str, Any]:
    """The migration plan plus what the retire rule would do in every slot right now (no change at all)."""
    from samcloud.assistant.scripts.library import retire_decisions
    from samcloud.assistant.scripts.slots import SLOTS

    report = migrate(dry_run=True)
    report["retire"] = {name: retire_decisions(name) for name in SLOTS}
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Map the old agent-script candidates to the tournament slots")
    parser.add_argument("--apply", action="store_true", help="apply the migration (default: dry run, no change)")
    args = parser.parse_args(argv)
    report = migrate(dry_run=not args.apply) if args.apply else dry_run_report()
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["dry_run_report", "migrate", "plan_migration"]
