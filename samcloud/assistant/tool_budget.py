# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tool-call budget of one automatic review turn: exploration cannot use up the calls the planned edits need.

A review turn used to have ONE limit (``settings.max_tool_calls``).  A model that measured and looked at photos until
that limit was reached could no longer apply the edits it had planned ("tool limit hit", "no tool budget").  The turn
budget is therefore split into pools:

* ``explore``: the batch limit (``max_tool_calls``) as before, for the read / measure / look tools (``element_fit``,
  ``points_in_box``, ``element_photos`` ...) and, while it lasts, for the edits too;
* ``edit``: a reserve (setting ``review_edit_reserve_calls``) only for the edit tools and the run's modelling scripts
  (``run_script`` and the adopted scripts propose edits).  When the batch limit is used up, the edits go on in this
  reserve; exploration never draws from it, so measuring and looking can never block the planned edits;
* ``photo``: a reserve (setting ``review_photo_reserve_calls``) for the photo operations and their verification
  (:data:`PHOTO_TOOLS`: ``photo_evidence``, ``fit_furniture_from_photos``, ``refit_wall_from_photos``,
  ``rerender_check``, ``cloud_quality``).  They use this reserve first, so they do not count against the exploration;
  only when it is empty they use what the batch limit left over.

Every applied edit adds one photo call (its ``rerender_check``), and a turn that follows a turn whose edits raised the
score (the score guard says so) gets ``review_budget_bonus_calls`` more edit and photo calls.  Nothing grows without
end: :attr:`ToolBudget.hard_cap` (setting ``review_tool_hard_cap``, 0 = the sum of the pools plus the bonus, never more
than :data:`ABSOLUTE_MAX_CALLS`) is the hard upper bound of one turn; the review's own time limit and turn cap stay.

Pure bookkeeping, no I/O.  :meth:`ToolBudget.to_dict` goes into the turn result and :func:`merge_budget` sums the
turns for the review report (``tool_budget``).
"""

from __future__ import annotations

from typing import Any, Iterable

EDIT_RESERVE_CALLS = 16  # edit calls of a turn that exploration can never use up
PHOTO_RESERVE_CALLS = 12  # photo operations + their checks of a turn, not counted against the exploration
BONUS_CALLS = 8  # extra edit and photo calls of a turn after a turn whose edits raised the score
ABSOLUTE_MAX_CALLS = 240  # no turn ever makes more tool calls than this
POOLS = ("explore", "edit", "photo")
ATTEMPT_RESERVE_CALLS = 12  # Variant measurements of a turn (attempt_variant), never the exploration budget
ATTEMPT_TOOLS = frozenset({"attempt_variant", "check_edit"})  # The dry run check_edit shares the attempt pool

PHOTO_TOOLS = frozenset({
    "photo_evidence",
    "fit_furniture_from_photos",
    "refit_wall_from_photos",
    "rerender_check",
    "compare_to_photos",  # the photo comparison of the compare -> edit -> compare loop
    "cloud_quality",
    "probe_mismatch",  # The root-cause probe before an edit (a verification, not exploration)
    "splat_view",  # a picture of the splat (only with a current splat)
    "furniture_shape_probe",  # TRELLIS shape probe of one unclean furniture item (slow, optional)
})
SCRIPT_TOOL_PREFIXES = ("run_script", "script_", "improve_slot_script")


def _int(value: Any, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number >= 0 else default


def base_name(name: Any) -> str:
    """The tool name without an agentic provider's prefix (``mcp__samcloud__move_wall`` -> ``move_wall``)."""
    text = str(name or "")
    return text.rsplit("__", 1)[-1] if "__" in text else text


class ToolBudget:
    """The pools of one turn (see the module doc).  ``edit_names``: the edit tools of the turn (``ToolDef.is_edit``),
    ``script_names``: the run's own script tools (they propose edits, so they use the edit pool)."""

    def __init__(self, explore: int, edit_reserve: int = EDIT_RESERVE_CALLS, photo_reserve: int = PHOTO_RESERVE_CALLS,
                 *, hard_cap: int = 0, bonus: int = 0, edit_names: Iterable[str] = (),
                 script_names: Iterable[str] = (), attempt_reserve: int = ATTEMPT_RESERVE_CALLS) -> None:
        self.limits = {"explore": max(0, int(explore)), "edit": max(0, int(edit_reserve)) + max(0, int(bonus)),
                       "photo": max(0, int(photo_reserve)) + max(0, int(bonus))}
        # The attempt pool (attempt_variant) is its own: never the exploration, within ABSOLUTE_MAX_CALLS
        self.attempt_limit = max(0, int(attempt_reserve))
        self.attempt_used = 0
        automatic = sum(self.limits.values()) + 2 * max(0, int(bonus))
        cap = int(hard_cap) if int(hard_cap or 0) > 0 else automatic
        self.hard_cap = max(1, min(ABSOLUTE_MAX_CALLS, cap))
        self.bonus = max(0, int(bonus))
        self.edit_names = {base_name(name) for name in edit_names}
        self.script_names = {base_name(name) for name in script_names}
        self.used = {pool: 0 for pool in POOLS}
        self.borrowed = 0  # photo calls that used the batch limit after their reserve, edit calls that used the reserve
        self.calls: dict[str, int] = {}
        self.refused: dict[str, int] = {}
        self.extensions = 0

    # ------------------------------------------------------------------------------------------------ factory
    @classmethod
    def for_turn(cls, settings: Any, explore: int, *, edit_names: Iterable[str] = (),
                 script_names: Iterable[str] = (), photo_reserve: int | None = None,
                 attempt_reserve: int | None = None) -> "ToolBudget":
        """The budget of one turn from the settings (code defaults when a key is missing)."""
        return cls(
            explore,
            _int(getattr(settings, "review_edit_reserve_calls", EDIT_RESERVE_CALLS), EDIT_RESERVE_CALLS),
            _int(getattr(settings, "review_photo_reserve_calls", PHOTO_RESERVE_CALLS), PHOTO_RESERVE_CALLS)
            if photo_reserve is None else _int(photo_reserve, 0),
            hard_cap=_int(getattr(settings, "review_tool_hard_cap", 0), 0),
            bonus=_int(getattr(settings, "review_budget_bonus", 0), 0),
            edit_names=edit_names,
            script_names=script_names,
            attempt_reserve=(
                _int(getattr(settings, "review_attempts_total", ATTEMPT_RESERVE_CALLS), ATTEMPT_RESERVE_CALLS)
                if bool(getattr(settings, "review_attempts", True)) else 0
            ) if attempt_reserve is None else _int(attempt_reserve, 0),
        )

    # --------------------------------------------------------------------------------------------- bookkeeping
    @property
    def total(self) -> int:
        return sum(self.used.values())

    def category(self, name: Any) -> str:
        """``photo`` | ``edit`` | ``explore`` of a tool name."""
        tool = base_name(name)
        if tool in PHOTO_TOOLS:
            return "photo"
        if tool in ATTEMPT_TOOLS:
            return "attempt"
        if tool in self.edit_names or tool in self.script_names or tool.startswith(SCRIPT_TOOL_PREFIXES):
            return "edit"
        return "explore"

    def left(self, pool: str) -> int:
        return max(0, self.limits.get(pool, 0) - self.used.get(pool, 0))

    def take(self, name: Any) -> bool:
        """Count one call of ``name``; False (and counted as refused) when its pool and the hard cap allow no more."""
        tool = base_name(name)
        pool = self.category(tool)
        allowed = False
        if pool == "attempt":
            allowed = self.attempt_used < self.attempt_limit and self.total + self.attempt_used < ABSOLUTE_MAX_CALLS
            self.attempt_used += 1 if allowed else 0
        elif self.total < self.hard_cap:
            # edits: the batch limit first, then their reserve; photos: their reserve first, then the batch limit
            order = {"explore": ("explore",), "edit": ("explore", "edit"), "photo": ("photo", "explore"),
                     "attempt": ()}[pool]
            for index, source in enumerate(order):
                if self.left(source) > 0:
                    self.used[source] += 1
                    self.borrowed += 1 if index else 0
                    allowed = True
                    break
        if allowed:
            self.calls[tool] = self.calls.get(tool, 0) + 1
        else:
            self.refused[tool] = self.refused.get(tool, 0) + 1
        return allowed

    def note_result(self, name: Any, ok: bool) -> None:
        """An applied edit earns one photo call for its check (``rerender_check``), within the hard cap."""
        if ok and self.category(name) == "edit":
            self.limits["photo"] += 1
            self.hard_cap = min(ABSOLUTE_MAX_CALLS, self.hard_cap + 1)

    def extend(self, calls: int, pools: Iterable[str] = POOLS) -> None:
        """More calls for ``pools`` (the QA correction round); the hard cap grows with it, never past the maximum."""
        calls = max(0, int(calls))
        if not calls:
            return
        for pool in pools:
            self.limits[pool] = self.limits.get(pool, 0) + calls
        self.hard_cap = min(ABSOLUTE_MAX_CALLS, self.hard_cap + calls)
        self.extensions += 1

    def can_call(self, pool: str) -> bool:
        """Whether one more call of ``pool`` would pass :meth:`take`."""
        if self.total >= self.hard_cap:
            return False
        return self.left(pool) > 0 or self.left("explore") > 0

    def exhausted(self) -> bool:
        """Nothing can be called any more (hard cap reached, or every pool used up)."""
        return not any(self.can_call(pool) for pool in POOLS)

    def hint(self) -> str:
        """The refusal text for the model: what is still possible."""
        if self.exhausted():
            return ("The tool-call budget of this turn is used up: call no more tools and give your final answer now "
                    "(the REVIEW line). Your edits so far are kept and go through the QA.")
        parts = []
        if self.can_call("edit"):
            parts.append(f"{min(self.left('edit') + self.left('explore'), self.hard_cap - self.total)} edit calls")
        if self.can_call("photo"):
            parts.append(f"{min(self.left('photo') + self.left('explore'), self.hard_cap - self.total)} photo calls (photo_evidence, "
                         "fit_furniture_from_photos, refit_wall_from_photos, rerender_check)")
        return ("The exploration budget of this turn is used up: no more measuring / looking. Still available: "
                + " and ".join(parts) + ". Apply the edits you planned now (with reason) and confirm them with "
                "rerender_check, then give your final answer.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "limits": dict(self.limits),
            "used": dict(self.used),
            "borrowed": int(self.borrowed),
            "hard_cap": int(self.hard_cap),
            "total": int(self.total),
            "bonus": int(self.bonus),
            "extensions": int(self.extensions),
            "calls": dict(self.calls),
            "refused": dict(self.refused),
            "attempt": {"limit": int(self.attempt_limit), "used": int(self.attempt_used)},
        }


def merge_budget(total: dict[str, Any] | None, turn: dict[str, Any] | None) -> dict[str, Any]:
    """Sum of the turn budgets of a review (``tool_budget`` of the report)."""
    result: dict[str, Any] = dict(total or {})
    result.setdefault("turns", 0)
    result.setdefault("limits", {pool: 0 for pool in POOLS})
    result.setdefault("used", {pool: 0 for pool in POOLS})
    result.setdefault("refused", {})
    for key in ("borrowed", "hard_cap", "total", "extensions", "bonus_turns", "limit_hits"):
        result.setdefault(key, 0)
    if not turn:
        return result
    result["turns"] += 1
    for pool in POOLS:
        result["limits"][pool] = int(result["limits"].get(pool, 0)) + int((turn.get("limits") or {}).get(pool, 0))
        result["used"][pool] = int(result["used"].get(pool, 0)) + int((turn.get("used") or {}).get(pool, 0))
    for key in ("borrowed", "hard_cap", "total", "extensions"):
        result[key] = int(result[key]) + int(turn.get(key, 0) or 0)
    if int(turn.get("bonus", 0) or 0) > 0:
        result["bonus_turns"] += 1
    refused = dict(turn.get("refused") or {})
    if refused:
        result["limit_hits"] += 1
    for tool, count in refused.items():
        result["refused"][tool] = int(result["refused"].get(tool, 0)) + int(count)
    return result


__all__ = ["ABSOLUTE_MAX_CALLS", "BONUS_CALLS", "EDIT_RESERVE_CALLS", "PHOTO_RESERVE_CALLS", "PHOTO_TOOLS", "POOLS",
           "ToolBudget", "base_name", "merge_budget"]
