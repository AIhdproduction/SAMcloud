# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Facade checks of the site scene: ``outdoor.facade_window_regularity``.

The windows of every facade (WindowElement -> OpeningElement -> host wall, :func:`samcloud.outdoor_model.buildings.facade_window_records`)
are grouped per facade line (building, wall direction and offset) and measured with
:func:`samcloud.buildings.facade_windows.regularity`: rows (one sill and lintel height per storey) and columns (stacked
windows with the same left / right edges) must agree to 3 cm.  Read-only, generic for any capture and roof type; a
facade with fewer than two windows has nothing to check.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from samcloud.assistant.quality.common import Skip, result
from samcloud.assistant.quality.model import Check

FACADE_ANGLE_DEG = 5.0      # host walls of one facade: directions within this ...
FACADE_OFFSET_M = 0.5       # ... and plane offsets within this
REGULAR_SCORE = 0.9         # a facade at or above this regularity passes


def facade_window_groups(elements: list[Any]) -> list[dict[str, Any]]:
    """Facades with their windows as facade rectangles: ``{"building_id", "windows": [{"id", "u0", "u1", "z0", "z1"}]}``."""
    from samcloud.outdoor_model.buildings import facade_window_records

    facades: list[dict[str, Any]] = []
    for record in facade_window_records(elements):
        p0, p1 = np.asarray(record["p0"], float)[:2], np.asarray(record["p1"], float)[:2]
        span = p1 - p0
        if float(np.linalg.norm(span)) < 1e-6:
            continue
        direction = span / float(np.linalg.norm(span))
        if direction[0] < -1e-9 or (abs(direction[0]) <= 1e-9 and direction[1] < 0):  # one orientation per line
            direction = -direction
        normal = np.array((-direction[1], direction[0]))
        offset = float(p0 @ normal)
        angle = math.degrees(math.atan2(direction[1], direction[0]))
        group = None
        for facade in facades:
            if facade["building_id"] != record["building_id"]:
                continue
            turn = abs((angle - facade["angle"] + 90.0) % 180.0 - 90.0)
            if turn <= FACADE_ANGLE_DEG and abs(offset - facade["offset"]) <= FACADE_OFFSET_M:
                group = facade
                break
        if group is None:
            group = {"building_id": record["building_id"], "angle": angle, "offset": offset, "direction": direction, "windows": []}
            facades.append(group)
        a, b = sorted((float(p0 @ group["direction"]), float(p1 @ group["direction"])))
        group["windows"].append({"id": record["window_id"], "kind": "window", "u0": a, "u1": b,
                                 "z0": float(record["sill_z"]), "z1": float(record["head_z"])})
    return facades


def check_facade_window_regularity(ctx: Any) -> Check:
    from samcloud.buildings.facade_windows import regularity

    facades = [f for f in facade_window_groups(list(ctx.scene.elements.values())) if len(f["windows"]) >= 2]
    if not facades:
        raise Skip("no facade with two or more windows")
    rows = rows_ok = columns = columns_ok = 0
    bad: list[str] = []
    findings: list[str] = []
    per_facade = []
    from samcloud.buildings.facade_windows import storey_levels

    for facade in facades:
        reg = regularity(facade["windows"])
        _levels, storey = storey_levels(facade["windows"])  # A window over several storeys breaks the grid
        tall = sum(1 for w in facade["windows"] if storey is not None and w["z1"] - w["z0"] > storey - 0.3)
        reg["rows"] += tall
        groups_now = reg["rows"] + reg["columns"]
        reg["score"] = round((reg["rows_ok"] + reg["columns_ok"]) / groups_now, 4) if groups_now else 1.0
        rows += reg["rows"]
        rows_ok += reg["rows_ok"]
        columns += reg["columns"]
        columns_ok += reg["columns_ok"]
        per_facade.append({"building": facade["building_id"], "windows": reg["windows"], "score": reg["score"]})
        if reg["score"] < REGULAR_SCORE:
            ids = [w["id"] for w in facade["windows"]]
            bad.extend(ids)
            findings.append(f"{facade['building_id']}: {reg['rows_ok']}/{reg['rows']} rows, {reg['columns_ok']}/{reg['columns']} columns consistent "
                            f"({reg['windows']} windows)")
    groups = rows + columns
    score = (rows_ok + columns_ok) / groups if groups else 1.0
    details = (f"{len(facades)} facades: {rows_ok}/{rows} window rows and {columns_ok}/{columns} columns consistent" if not findings else
               "; ".join(findings[:6]) + " -- windows of one storey share sill and lintel, stacked windows share their edges")
    return result("outdoor.facade_window_regularity", score, not findings, details, bad,
                  metrics={"facades": len(facades), "rows": rows, "rows_ok": rows_ok, "columns": columns, "columns_ok": columns_ok,
                           "per_facade": per_facade})


# ------------------------------------------------------------------------------------------------ window rules
def _window_rows(facades: list[dict[str, Any]]):
    from samcloud.buildings.facade_windows import storey_levels, window_settings

    cfg = window_settings(None)
    for facade in facades:
        levels, storey = storey_levels(facade["windows"], cfg)
        yield facade, cfg, levels, storey


def check_window_size_plausible(ctx: Any) -> Check:
    """Every window is at least ``rule_min_m`` x ``rule_min_m``, at most ``rule_max_width_m`` wide and at most the
    storey height minus ``storey_margin_m`` high (no window over several storeys, see
    :func:`samcloud.buildings.facade_windows.window_rules`)."""
    facades = facade_window_groups(list(ctx.scene.elements.values()))
    windows = [w for f in facades for w in f["windows"]]
    if not windows:
        raise Skip("no windows")
    bad, texts = [], []
    for facade, cfg, _levels, storey in _window_rows(facades):
        for w in facade["windows"]:
            width, height = w["u1"] - w["u0"], w["z1"] - w["z0"]
            problem = ""
            if min(width, height) < float(cfg["rule_min_m"]):
                problem = f"{width:.2f} x {height:.2f} m is below {cfg['rule_min_m']:.2f} m"
            elif width > float(cfg["rule_max_width_m"]):
                problem = f"{width:.2f} m wide (max {cfg['rule_max_width_m']:.1f} m)"
            elif storey is not None and height > storey - float(cfg["storey_margin_m"]):
                problem = f"{height:.2f} m high spans storeys (storey {storey:.2f} m)"
            if problem:
                bad.append(w["id"])
                texts.append(f"{w['id']}: {problem}")
    details = (f"{len(windows)} windows of plausible size" if not bad else "; ".join(texts[:6]) +
               " -- drop / merge tiny windows, split windows at the storey slabs")
    return result("outdoor.window_size_plausible", 1.0 - len(bad) / len(windows), not bad, details, bad,
                  metrics={"windows": len(windows), "bad": len(bad)})


def check_window_row_alignment(ctx: Any) -> Check:
    """The windows of one row (storey) share one sill and one lintel line (3 cm): the row half of
    ``facade_window_regularity`` on its own, so a broken row is named even when the columns are fine."""
    from samcloud.buildings.facade_windows import _rows

    facades = [f for f in facade_window_groups(list(ctx.scene.elements.values())) if len(f["windows"]) >= 2]
    if not facades:
        raise Skip("no facade with two or more windows")
    total = ok = 0
    bad: list[str] = []
    texts: list[str] = []
    for facade, cfg, _levels, _storey in _window_rows(facades):
        windows = facade["windows"]
        for group in (g for g in _rows(windows, float(cfg["row_tolerance_m"])) if len(g) >= 2):
            total += 1
            spread = max(float(np.ptp([windows[i]["z0"] for i in group])), float(np.ptp([windows[i]["z1"] for i in group])))
            if spread <= float(cfg["consistent_m"]):
                ok += 1
            else:
                bad.extend(windows[i]["id"] for i in group)
                texts.append(f"{facade['building_id']}: a row of {len(group)} windows with sills / lintels {spread * 100:.0f} cm apart")
    if not total:
        raise Skip("no window row")
    details = (f"{ok} window rows aligned" if not texts else "; ".join(texts[:6]) + " -- one sill and one lintel per row")
    return result("outdoor.window_row_alignment", ok / total, not texts, details, bad, metrics={"rows": total, "rows_ok": ok})


def check_window_overlap(ctx: Any) -> Check:
    """Windows of one facade do not overlap and keep ``min_spacing_m`` (minus 1 cm) to their row neighbours."""
    from samcloud.buildings.facade_windows import window_settings

    spacing = float(window_settings(None)["min_spacing_m"]) - 0.01
    facades = [f for f in facade_window_groups(list(ctx.scene.elements.values())) if len(f["windows"]) >= 2]
    if not facades:
        raise Skip("no facade with two or more windows")
    pairs = 0
    bad: list[str] = []
    texts: list[str] = []
    for facade in facades:
        windows = sorted(facade["windows"], key=lambda w: w["u0"])
        for i, a in enumerate(windows):
            for b in windows[i + 1:]:
                if b["u0"] - a["u1"] >= spacing:
                    break
                if min(a["z1"], b["z1"]) - max(a["z0"], b["z0"]) <= 0:
                    continue
                pairs += 1
                bad.extend([a["id"], b["id"]])
                gap = b["u0"] - a["u1"]
                texts.append(f"{a['id']} / {b['id']}: " + (f"overlap {-gap * 100:.0f} cm" if gap < 0 else f"only {gap * 100:.0f} cm apart"))
    windows = sum(len(f["windows"]) for f in facades)
    details = (f"{windows} windows without overlap" if not texts else "; ".join(texts[:6]) + " -- separate the windows (>= 5 cm, a mullion)")
    return result("outdoor.window_overlap", 1.0 - min(1.0, 2 * pairs / max(windows, 1)), not texts, details, sorted(set(bad)),
                  metrics={"windows": windows, "pairs": pairs})


FUNCTIONS = {"outdoor.facade_window_regularity": check_facade_window_regularity,
             "outdoor.window_size_plausible": check_window_size_plausible,
             "outdoor.window_row_alignment": check_window_row_alignment,
             "outdoor.window_overlap": check_window_overlap}

__all__ = ["FUNCTIONS", "check_facade_window_regularity", "check_window_overlap", "check_window_row_alignment",
           "check_window_size_plausible", "facade_window_groups"]
