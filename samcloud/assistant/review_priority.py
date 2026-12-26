# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Order of work and time budget of the review batches.

A live drone run (219 elements): the time limit ended the review after 162 elements; 57 were never looked at, and the
batches were in type order.  Now:

* **Order** (:class:`Priority`): tier 0 = buildings, the rebuild / building candidates
  (:func:`samcloud.assistant.domains.outdoor_rebuild.review_building_candidates`) and every element named by a failing
  HARD check (:data:`samcloud.assistant.score_guard.GATE_HARD`); tier 1 = elements with a large defect (named by a
  failing check with a large weighted loss) and the todo items of the visual pass; tier 2 = the rest; tier 3 = small
  items (single fence posts / short fences, small walls, short curbs, manholes).  The usual type / spatial batches
  (``make_batches``) stay and are ordered by their best tier (small items get batches of their own).  Indoor keeps its
  type order (walls, openings, furniture, rooms: later types depend on the earlier ones); the tiers still decide what
  must be reviewed and the lean batches.
* **Lean batches** (:class:`LeanPlanner`): when the measured pace says the remaining batches will not fit the time
  left, the rest is reviewed in lean batches (``review_lean_batch_factor`` x the batch size, ``review_lean_photos``
  photos, text-only overview: the dossier line and the numbers) instead of not at all.
* **Coverage** (:func:`coverage_report`): how many elements were reviewed normally, in lean batches and skipped, with
  the reasons -- the report field ``coverage``.  Goal: no building and no element with a failing hard check stays
  unreviewed.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable

LOGGER = logging.getLogger(__name__)

TIER_NAMES = ("buildings / hard defects", "large defects / todo", "normal", "small items")
# checks whose failing buildings are reviewed first (invisible windows, extra edges / kinks, bevelled corners)
EARLY_CHECKS = frozenset({"outdoor.facade_windows", "outdoor.windows_in_wall", "outdoor.facade_straight",
                          "outdoor.corners_sharp", "outdoor.roof_edges_straight"})
LARGE_LOSS = 0.5  # weight x (1 - score) of a failing check from which its elements count as large defects
SMALL_LENGTH_M = 2.0  # fences / walls / curbs shorter than this are small items
SMALL_TYPES = ("manhole",)
MAX_LEAN_BATCH = 40  # a real site with 2014 objects got lean batches of ~200 with 2 photos: "checked" in name only
LEAN_OBJECTS_PER_PHOTO = 5
LEAN_SAFETY = 1.15  # the remaining batches must fit 1.15 x the measured pace, else the rest goes lean


def _type(row: dict[str, Any]) -> str:
    return str(row.get("type") or row.get("kind") or "")


def _number(row: dict[str, Any], *names: str) -> float | None:
    for name in names:
        value = row.get(name)
        try:
            if value is not None:
                return float(value)
        except (TypeError, ValueError):
            continue
    return None


def is_small(row: dict[str, Any]) -> bool:
    """Single fence posts / short fences, small walls, short curbs and manholes (generic: by type and length)."""
    kind = _type(row)
    if kind in SMALL_TYPES:
        return True
    if kind in ("fence", "site_wall", "curb"):
        length = _number(row, "length_m", "length")
        return length is not None and length < SMALL_LENGTH_M
    return False


@dataclass
class Priority:
    """The tiers of one review's elements (see the module doc)."""

    tiers: dict[str, int] = field(default_factory=dict)  # element id -> tier
    reasons: dict[str, str] = field(default_factory=dict)  # element id -> why it is in tier 0 / 1
    hard_ids: set[str] = field(default_factory=set)
    focus_types: frozenset[str] = frozenset()  # element types of the project focus: their batches come first

    @classmethod
    def build(cls, domain: Any, base: Any, rows: list[dict[str, Any]], kind: str,
              failing: list[dict[str, Any]], *, project: Any = None, candidates: list[dict[str, Any]] | None = None,
              shell: dict[str, list[str]] | None = None) -> "Priority":
        from samcloud.assistant.score_guard import GATE_HARD

        out = cls()
        known = {str(row.get("id")) for row in rows if row.get("id") is not None}
        if candidates is None and str(kind) == "outdoor":
            try:
                from samcloud.assistant.domains.outdoor_rebuild import review_building_candidates

                candidates = review_building_candidates(base, None, limit=40, project=project)
            except Exception as error:  # noqa: BLE001 - ordered without the candidates
                LOGGER.info("review priority: building candidates unavailable (%s)", type(error).__name__)
                candidates = []
        for row in candidates or []:
            element_id = str(row.get("id"))
            if element_id in known:
                out._set(element_id, 0, f"{row.get('op') or 'rebuild'} candidate: {row.get('finding') or ''}"[:120])
        for element_id, texts in (shell or {}).items():  # wall in a stair, hole in the shell, part in the air
            if element_id in known:
                out._set(element_id, 0, f"shell: {texts[0]}"[:120])
        for row in failing or []:
            check = str(row.get("id") or "")
            loss = float(row.get("weight") or 0.0) * (1.0 - float(row.get("score") or 0.0))
            for element_id in [str(item) for item in row.get("element_ids") or []]:
                if element_id not in known:
                    continue
                if check in GATE_HARD:
                    out.hard_ids.add(element_id)
                    out._set(element_id, 0, f"failing hard check {check}")
                elif check in EARLY_CHECKS:
                    out._set(element_id, 0, f"early check {check}")
                elif loss >= LARGE_LOSS:
                    out._set(element_id, 1, f"large defect: {check}")
        for row in rows:
            element_id = str(row.get("id"))
            if element_id in out.tiers:
                continue
            if _type(row) == "building":
                out._set(element_id, 0, "building")
            elif is_small(row):
                out.tiers[element_id] = 3
            else:
                out.tiers[element_id] = 2
        return out

    def _set(self, element_id: str, tier: int, reason: str) -> None:
        if element_id not in self.tiers or tier < self.tiers[element_id]:
            self.tiers[element_id] = tier
            self.reasons[element_id] = reason

    def add_todo(self, ids: list[str]) -> None:
        for element_id in ids:
            self._set(str(element_id), 1, "todo of the visual pass")

    def tier_of(self, element_id: str) -> int:
        return int(self.tiers.get(str(element_id), 2))

    def must_review(self, element_id: str) -> bool:
        """Tier 0 (buildings, candidates, failing hard checks): never left unreviewed."""
        return self.tier_of(element_id) == 0

    def order(self, rows: list[dict[str, Any]], size: int, make_batches: Callable[..., list[list[dict[str, Any]]]],
              kind: str | None = None) -> list[list[dict[str, Any]]]:
        """:meth:`_order` with the batches that hold elements of the project focus first (stable otherwise)."""
        batches = self._order(rows, size, make_batches, kind)
        if not self.focus_types:
            return batches
        return sorted(batches, key=lambda batch: not any(_type(row) in self.focus_types for row in batch))

    def _order(self, rows: list[dict[str, Any]], size: int, make_batches: Callable[..., list[list[dict[str, Any]]]],
               kind: str | None = None) -> list[list[dict[str, Any]]]:
        """The type / spatial batches of ``make_batches`` (small items cut into batches of their own), ordered by
        their best tier, then their mean tier (stable: the type order stays inside a tier).  The number of batches
        stays that of ``make_batches`` apart from the separate small-item batches."""
        kind = kind or ("outdoor" if any(_type(row) in ("building", "site_wall", "fence") for row in rows) else "indoor")
        valid = [row for row in rows if row.get("id") is not None]
        if kind != "outdoor":  # indoor keeps its type order (walls, openings, furniture, rooms: later ones depend on it)
            batches = make_batches(valid, size, kind)
            types = list(dict.fromkeys(_type(batch[0]) for batch in batches if batch))
            return sorted(batches, key=lambda batch: (types.index(_type(batch[0])), 0 if any(
                self.reasons.get(str(row["id"]), "").startswith("shell: ") for row in batch) else 1) if batch else (len(types), 1))
        small = [row for row in valid if self.tier_of(str(row["id"])) == 3]
        rest = [row for row in valid if self.tier_of(str(row["id"])) != 3]
        batches = (make_batches(rest, size, kind) if rest else []) + (make_batches(small, size, kind) if small else [])

        def key(batch: list[dict[str, Any]]) -> tuple[int, float]:
            tiers = [self.tier_of(str(row["id"])) for row in batch] or [2]
            return min(tiers), sum(tiers) / float(len(tiers))

        return sorted(batches, key=key)

    def counts(self) -> dict[str, int]:
        result = {name: 0 for name in TIER_NAMES}
        for tier in self.tiers.values():
            result[TIER_NAMES[min(int(tier), len(TIER_NAMES) - 1)]] += 1
        return result

    def describe(self) -> str:
        counts = self.counts()
        return ("priority: " + ", ".join(f"{count} {name}" for name, count in counts.items() if count)
                + " (first tier first, small items last)")


@dataclass
class LeanPlanner:
    """Decides when the remaining batches switch to lean batches (measured pace vs time left)."""

    factor: int = 3
    photos: int = 2
    lean: bool = False
    batches_done: int = 0
    seconds_done: float = 0.0
    switched_at: int | None = None

    @classmethod
    def from_settings(cls, settings: Any) -> "LeanPlanner":
        return cls(factor=max(1, int(getattr(settings, "review_lean_batch_factor", 3) or 3)),
                   photos=max(0, int(getattr(settings, "review_lean_photos", 2) or 0)))

    def note_batch(self, seconds: float) -> None:
        self.batches_done += 1
        self.seconds_done += max(0.0, float(seconds))

    def pace(self) -> float | None:
        return None if self.batches_done == 0 else self.seconds_done / float(self.batches_done)

    def should_switch(self, remaining_batches: int, time_left_s: float) -> bool:
        """True when the remaining normal batches would not fit ``time_left_s`` at the measured pace."""
        if self.lean or remaining_batches <= 0:
            return False
        pace = self.pace()
        if pace is None or self.batches_done < 2:
            return False
        return pace * remaining_batches * LEAN_SAFETY > max(0.0, float(time_left_s))

    def lean_batches(self, rows: list[dict[str, Any]], size: int, priority: Priority | None,
                     make_batches: Callable[..., list[list[dict[str, Any]]]], kind: str,
                     time_left_s: float | None = None) -> list[list[dict[str, Any]]]:
        """The remaining rows in lean batches (``factor`` x ``size``; with a measured pace the batch size grows so
        more rows fit the time left, up to ``MAX_LEAN_BATCH``), tier by tier, with photos by the batch size.  Rows
        that still do not fit are reported as not checked instead of being waved through in a huge batch."""
        self.lean = True
        lean_size = max(1, int(size) * self.factor)
        pace = self.pace()
        if pace and time_left_s is not None and time_left_s > 0:
            slots = max(1, int(time_left_s / (pace * 1.1)))
            lean_size = max(lean_size, min(MAX_LEAN_BATCH, int(math.ceil(len(rows) / float(slots)))))
        if self.photos:
            self.photos = max(self.photos, math.ceil(min(lean_size, len(rows)) / LEAN_OBJECTS_PER_PHOTO))
        # the usual order (tier, type, place), then cut into lean batches across types: few, larger turns
        ordered = (priority.order(rows, len(rows) or 1, make_batches, kind) if priority is not None
                   else make_batches(rows, len(rows) or 1, kind))
        flat = [row for batch in ordered for row in batch]
        return [flat[start:start + lean_size] for start in range(0, len(flat), lean_size)]


def coverage_report(rows: list[dict[str, Any]], checked: set[str], lean_ids: set[str], priority: Priority | None,
                    stop_reason: str = "") -> dict[str, Any]:
    """``{"total", "reviewed", "lean", "skipped", "skipped_reasons", "must_review_skipped", "tiers"}``."""
    ids = [str(row.get("id")) for row in rows if row.get("id") is not None]
    reviewed = [element_id for element_id in ids if element_id in checked and element_id not in lean_ids]
    lean = [element_id for element_id in ids if element_id in checked and element_id in lean_ids]
    skipped = [element_id for element_id in ids if element_id not in checked]
    reasons: dict[str, int] = {}
    for element_id in skipped:
        why = stop_reason or "not reached"
        reasons[why] = reasons.get(why, 0) + 1
    must = [element_id for element_id in skipped if priority is not None and priority.must_review(element_id)]
    out = {"total": len(ids), "reviewed": len(reviewed), "lean": len(lean), "skipped": len(skipped),
           "skipped_reasons": reasons, "must_review_skipped": must[:20], "skipped_ids": skipped[:40]}
    if priority is not None:
        out["tiers"] = priority.counts()
    return out


__all__ = ["LeanPlanner", "Priority", "TIER_NAMES", "coverage_report", "is_small"]
