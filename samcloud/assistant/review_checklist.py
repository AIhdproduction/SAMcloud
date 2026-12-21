# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Compare the final turn's claims with measurements after all rollbacks."""

from __future__ import annotations

import logging
import math
import re
from typing import Any

from samcloud.assistant.prompts_review import domain_module


def _line_metrics(domain: Any) -> dict[str, dict[str, Any]]:
    """Recheck the final axes, including lines that were edited in the last turn."""
    from samcloud.assistant.domains.outdoor_edits import kind_of
    from samcloud.assistant.review_tools_outdoor import _line_fit

    model = domain.load_base()
    cloud = domain.tool_context(model, tier="full").get_cloud()
    result = {}
    for element in model.elements.values():
        kind = kind_of(element)
        if kind not in ("site_wall", "curb", "marking"):
            continue
        row = result.setdefault("line:" + kind, {"total": 0, "measured": 0, "worst_p90_m": None, "unresolved": []})
        row["total"] += 1
        fit = _line_fit(cloud, model, element, kind)
        distance = fit.get("p90_m")
        if distance is not None and math.isfinite(distance):
            row["measured"] += 1
            row["worst_p90_m"] = max(row["worst_p90_m"] or 0.0, distance)
        if fit.get("doubtful", True) or distance is None or not math.isfinite(distance):
            row["unresolved"].append(str(element.id))
    return result


def completion_rows(report: Any, card: Any, claims: dict[str, str], domain: Any = None) -> list[dict[str, Any]]:
    """A missing answer, photo, measurement or failed final check leaves the topic open."""
    checks = {item.id: item for item in getattr(card, "checks", []) or [] if not getattr(item, "skipped", False)}
    lines = {}
    if report.kind == "outdoor" and domain is not None and card is not None:
        try:
            lines = _line_metrics(domain)
        except Exception as error:  # A missing cloud must not prevent writing the other findings.
            logging.getLogger(__name__).info("Final line measurements unavailable (%s)", type(error).__name__)
    rows = []
    for key, _, task, required in domain_module(report.kind).CHECKLIST:
        claim = claims.get(key, "")
        evidence, issues = {}, []
        if not re.match(r"^(ok|fixed):", claim, re.I) or not re.search(r"\d\s*(?:mm|cm|m\b|%|/|points?\b)", claim):
            issues.append("Open or missing measured answer")
        if not report.photos_enabled or not report.photos_used:
            issues.append("No review photos delivered")
        for name in required:
            if name.startswith("line:"):
                if name in lines:
                    evidence[name] = lines[name]
                    if not lines[name]["unresolved"]:
                        continue
                issues.append(name)
                continue
            check_id = f"{report.kind}.{name}"
            check = checks.get(check_id)
            if check is not None and math.isfinite(check.score):
                data = {"score": round(check.score, 4), "details": str(check.details or "")[:240]}
                metrics = getattr(check, "metrics", None) or {}
                evidence[check_id] = data
                if name == "opening_fit":
                    # A passing door or wall gap says nothing about window sills and heads.
                    data.update(windows=metrics.get("windows"), windows_measured=metrics.get("windows_measured"))
                    if not data["windows"] or data["windows"] != data["windows_measured"]:
                        issues.append("Incomplete window measurements")
                if name == "roof_fit_strict":
                    distances = [item["p90_m"] for item in (metrics.get("roofs") or {}).values()
                                 if isinstance(item, dict) and isinstance(item.get("p90_m"), (int, float))
                                 and math.isfinite(item["p90_m"])]
                    if distances:
                        data.update(measured=len(distances), worst_p90_m=max(distances))
                    else:
                        issues.append("No roof distances")
                if check.passed:
                    continue
            issues.append(check_id)
        rows.append({"id": key, "task": task, "status": "open" if issues else "verified",
                     "answer": claim, "evidence": evidence, "issues": issues})
    return rows
