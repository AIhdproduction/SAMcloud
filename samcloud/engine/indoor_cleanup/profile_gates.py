# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Profile-engine steps of the chain: STR-A structure gates, SRV-A service gates and (optionally) the
generic ``indoor`` class profiles with ``after_instances: true``. They run in memory through
:func:`samcloud.engine.profiles.engine.apply_profiles` on the current labels and instance ids."""

from __future__ import annotations

from samcloud.engine.indoor_cleanup.common import Context, StepResult


def run_profile_section(ctx: Context, section, stage: str = "after_instances") -> StepResult:
    from samcloud.engine.profiles.engine import apply_profiles

    if section is None or not section.has_work:
        return StepResult(skipped="no active profile")
    scores = ctx.scores or None
    if ctx.recipients is not None:
        section, scores = restrict_recipients(ctx, section, scores)
    messages: list[str] = []
    result = apply_profiles(
        ctx.xyz, ctx.labels, scores, ctx.instance_id if ctx.has_instances else None, section, "indoor",
        "apply", rgb=ctx.rgb, fine_terms=ctx.shared.get("fine_terms"), fine_labels=ctx.shared.get("fine_labels"),
        units_per_metre=1.0, stage=stage, log=messages.append,
    )
    report = result.report
    stats = {"per_class": {name: {key: entry.get(key) for key in ("segments", "points", "segments_failed",
                                                                  "points_failed", "fail_reasons", "actions")
                                  if key in entry}
                           for name, entry in (report.get("per_class") or {}).items()},
             "messages": messages, "engine_seconds": report.get("seconds")}
    deleted = ~result.keep
    labels = result.labels.astype(ctx.labels.dtype, copy=False)
    return StepResult(labels=labels, delete=deleted if deleted.any() else None, stats=stats,
                      recipient_exempt=host_returns(ctx, section, labels))


def host_returns(ctx: Context, section, labels):
    """Changes that a ``host`` action with an explicit class list may have made (return of a patch to the class of
    the plane it lies on): point of a profiled class -> one of that profile's host classes. These are exempt from
    the chain's recipient whitelist; a ``host`` action without a class list gets no exemption."""
    import numpy as np

    exempt = None
    for profile in section.classes.values():
        if not profile.active:
            continue
        actions = list(profile.on_fail) + [a for sub in profile.fine_terms.values() for a in (sub.on_fail or [])]
        hosts = [name for a in actions if a.action == "host" for name in (a.params.get("classes") or [])]
        if not hosts:
            continue
        hit = (ctx.labels == profile.class_id) & np.isin(labels, ctx.cids(hosts))
        exempt = hit if exempt is None else exempt | hit
    return exempt


def restrict_recipients(ctx: Context, section, scores):
    """Copy of ``section`` whose ``neighbour`` fallbacks only consider the allowed recipient classes, and score
    arrays whose ``top2_class`` / ``win2_class`` read 0 (no candidate) where the class is not allowed."""
    import copy

    import numpy as np

    allowed = ctx.recipient_mask()
    names = [ctx.name(i) for i in range(len(ctx.class_names)) if i > 0 and allowed[i]]
    section = copy.deepcopy(section)
    for profile in section.classes.values():
        actions = list(profile.on_fail) + [action for sub in profile.fine_terms.values() for action in (sub.on_fail or [])]
        for action in actions:
            if action.action == "neighbour":
                given = action.params.get("classes")
                action.params["classes"] = [name for name in (given or names) if name in names] or ["unknown"]
    if scores:
        scores = dict(scores)
        for column in ("top2_class", "win2_class"):
            if column in scores:
                values = np.asarray(scores[column])
                ok = allowed[np.clip(values.astype(np.int64), 0, len(allowed) - 1)]
                scores[column] = np.where(ok, values, 0).astype(values.dtype)
    return section, scores


def run_structure_gates(ctx: Context, p: dict, section=None) -> StepResult:
    """STR-A: stairs / railing / column / beam / steel structure components must pass their geometry gates."""
    return run_profile_section(ctx, section)


def run_service_gates(ctx: Context, p: dict, section=None) -> StepResult:
    """SRV-A (reduced): ceiling equipment hangs from the ceiling, pipes are linear."""
    return run_profile_section(ctx, section)
