# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Scale check from known dimensions: is the model metrically right, measured on things whose size is known?

Known dimensions (plausible standard ranges, generic for every capture):

=================  ==============  ===========================================================================
basis              range (m)       taken from
=================  ==============  ===========================================================================
``door_height``    2.00 - 2.10     indoor doors with a measured head; outdoor door openings
``step``           0.15 - 0.19     stair risers (model stairs / detections)
``parapet``        0.90 - 1.10     railings on roofs / walls (outdoor), measured window sills (indoor)
``storey_height``  2.60 - 3.20     the spacing of the window rows of a facade (outdoor), storey data
=================  ==============  ===========================================================================

A value inside its range gives the factor 1.0; a value outside gives ``nearest bound / value`` (the factor the model
would have to be scaled by).  Values far outside (below 0.8 x the lower or above 1.25 x the upper bound) are not
standard elements (a garage door, a shop front, a 1.5 m garden railing) and are left out (counted in ``excluded``).
The scale factor is the median of the factors of all bases; the uncertainty combines their spread and the ranges.
A deviation above ``review_scale_warn`` (3 %) is a warning for the AI.  The check only measures; nothing is scaled.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

KNOWN: dict[str, tuple[float, float]] = {
    "door_height": (2.00, 2.10),
    "step": (0.15, 0.19),
    "parapet": (0.90, 1.10),
    "storey_height": (2.60, 3.20),
}
LOW_OUT, HIGH_OUT = 0.8, 1.25  # outside [0.8 * low, 1.25 * high]: not a standard element of that kind
WARN = 0.03
ROW_TOLERANCE_M = 0.35  # window sills within this height form one row
MAX_IDS = 8


def factor_of(basis: str, value: float) -> float | None:
    """The scale factor one measurement asks for (1.0 inside the range), None for a non-standard value."""
    low, high = KNOWN[basis]
    value = float(value)
    if not math.isfinite(value) or value <= 0 or value < LOW_OUT * low or value > HIGH_OUT * high:
        return None
    if low <= value <= high:
        return 1.0
    return (low if value < low else high) / value


def evaluate(measurements: Iterable[dict[str, Any]], *, warn: float = WARN) -> dict[str, Any]:
    """The scale check of ``measurements`` (``{"basis", "value", "id"}``): ``{"factor", "deviation_pct",
    "uncertainty_pct", "basis": {basis: {"n", "median_m", "range_m", "factor", "ids"}}, "excluded", "warn", "text"}``."""
    rows = [dict(item) for item in measurements if isinstance(item, dict) and item.get("basis") in KNOWN]
    factors: list[float] = []
    half_widths: list[float] = []
    basis: dict[str, dict[str, Any]] = {}
    excluded: dict[str, int] = {}
    for row in rows:
        try:
            value = float(row["value"])
        except (TypeError, ValueError, KeyError):
            continue
        name = str(row["basis"])
        factor = factor_of(name, value)
        if factor is None:
            excluded[name] = excluded.get(name, 0) + 1
            continue
        low, high = KNOWN[name]
        factors.append(factor)
        half_widths.append((high - low) / (high + low))
        entry = basis.setdefault(name, {"values": [], "factors": [], "ids": []})
        entry["values"].append(value)
        entry["factors"].append(factor)
        if row.get("id") is not None and len(entry["ids"]) < MAX_IDS:
            entry["ids"].append(str(row["id"]))
    out: dict[str, Any] = {"known_ranges_m": {key: list(value) for key, value in KNOWN.items()}, "excluded": excluded,
                           "warn_above_pct": round(100.0 * float(warn), 1)}
    if not factors:
        out.update(factor=None, deviation_pct=None, uncertainty_pct=None, basis={}, warn=False,
                   text="scale check: no element of known size in the model (doors, steps, railings, window rows)")
        return out
    values = np.asarray(factors, dtype=float)
    factor = float(np.median(values))
    spread = 1.4826 * float(np.median(np.abs(values - factor))) if len(values) > 1 else 0.0
    uncertainty = (spread + float(np.mean(half_widths))) / math.sqrt(len(values))
    out["basis"] = {name: {"n": len(entry["values"]), "median_m": round(float(np.median(entry["values"])), 3),
                           "range_m": list(KNOWN[name]), "factor": round(float(np.median(entry["factors"])), 4),
                           "ids": entry["ids"]} for name, entry in basis.items()}
    deviation = factor - 1.0
    out.update(factor=round(factor, 4), deviation_pct=round(100.0 * deviation, 2),
               uncertainty_pct=round(100.0 * uncertainty, 2), measurements=len(values),
               warn=abs(deviation) > float(warn))
    names = ", ".join(f"{name} x{entry['n']} (median {entry['median_m']:.2f} m)" for name, entry in out["basis"].items())
    out["text"] = (f"scale check: factor {factor:.3f} ({100.0 * deviation:+.1f} %, +-{100.0 * uncertainty:.1f} %) from "
                   f"{names}")
    if out["warn"]:
        out["text"] += (f" -- WARNING: the known dimensions deviate more than {100.0 * float(warn):.0f} %: the model "
                        "may be scaled wrong; measure before you resize elements (nothing is scaled automatically)")
    return out


# --------------------------------------------------------------------------------------------- measurements
def _value(params: Any, name: str) -> Any:
    return params.get(name) if isinstance(params, dict) else getattr(params, name, None)


def _kind(element: Any) -> str:
    kind = getattr(element, "kind", None)
    if kind is None and isinstance(element, dict):
        kind = element.get("kind")
    return str(getattr(kind, "value", kind) or "")


def _params(element: Any) -> Any:
    return element.get("params") if isinstance(element, dict) else getattr(element, "params", None)


def indoor_measurements(plan: Any) -> list[dict[str, Any]]:
    """Doors (measured head), windows (measured sill = parapet), stair risers of an indoor plan."""
    out: list[dict[str, Any]] = []
    for opening in getattr(plan, "openings", None) or []:
        measured = str(getattr(opening, "height_source", "default") or "default") != "default"
        if not measured:
            continue
        if getattr(opening, "kind", "") == "door":
            out.append({"basis": "door_height", "value": float(opening.head_m) - float(opening.sill_m or 0.0),
                        "id": opening.id})
        elif getattr(opening, "kind", "") == "window" and float(opening.sill_m or 0.0) > 0.3:
            out.append({"basis": "parapet", "value": float(opening.sill_m), "id": opening.id})
    out += stair_measurements(getattr(plan, "stairs", None) or [])
    return out


def stair_measurements(stairs: Iterable[Any]) -> list[dict[str, Any]]:
    out = []
    for index, stair in enumerate(stairs):
        data = stair if isinstance(stair, dict) else getattr(stair, "__dict__", {})
        for key in ("riser_m", "riser_height_m", "step_height_m", "rise_m", "riser"):
            if data.get(key) is not None:
                out.append({"basis": "step", "value": float(data[key]), "id": data.get("id", f"stair-{index}")})
                break
    return out


def _footprints(elements: list[Any]) -> list[Any]:
    try:
        from samcloud.assistant.domains.outdoor_selection import mesh_footprint
    except Exception:  # noqa: BLE001
        return []
    shapes = []
    for element in elements:
        if _kind(element) != "building":
            continue
        try:
            footprint = mesh_footprint(element)
        except Exception:  # noqa: BLE001
            footprint = None
        if footprint is not None and not footprint.is_empty:
            shapes.append(footprint)
    return shapes


def outdoor_measurements(scene: Any) -> list[dict[str, Any]]:
    """Door openings, railings on buildings and window-row spacing (storeys) of an outdoor Scene."""
    elements_map = getattr(scene, "elements", None) or {}
    elements = list(elements_map.values()) if isinstance(elements_map, dict) else list(elements_map)
    by_id = {str(getattr(element, "id", "")): element for element in elements}
    out: list[dict[str, Any]] = []
    door_openings = {str(_value(_params(element), "opening_id")) for element in elements if _kind(element) == "door"}
    for opening_id in sorted(door_openings):
        opening = by_id.get(opening_id)
        height = _value(_params(opening), "height") if opening is not None else None
        if height is not None:
            out.append({"basis": "door_height", "value": float(height), "id": opening_id})
    shapes = _footprints(elements)
    if shapes:
        from shapely.geometry import Point

        for element in elements:
            if _kind(element) != "fence":
                continue
            params = _params(element)
            axis = _value(params, "axis") or []
            height = _value(params, "height")
            if len(axis) < 2 or height is None:
                continue
            mid = axis[len(axis) // 2]
            if any(shape.buffer(0.3).contains(Point(float(mid[0]), float(mid[1]))) for shape in shapes):
                out.append({"basis": "parapet", "value": float(height), "id": getattr(element, "id", None)})
    # storeys: per building the absolute sill levels of its windows form rows; the spacing of rows is a storey
    rows_by_building: dict[str, list[float]] = {}
    for element in elements:
        if _kind(element) != "opening" or str(getattr(element, "id", "")) in door_openings:
            continue
        params = _params(element)
        host = by_id.get(str(_value(params, "host_wall_id")))
        sill = _value(params, "sill_height")
        if host is None or sill is None:
            continue
        base = _value(_params(host), "base_offset")
        if base is None:
            continue
        building = str(getattr(element, "building_id", None) or getattr(host, "building_id", None) or "")
        rows_by_building.setdefault(building, []).append(float(base) + float(sill))
    for building, levels in rows_by_building.items():
        for spacing in storey_spacings(levels):
            out.append({"basis": "storey_height", "value": spacing, "id": building or None})
    return out


def storey_spacings(levels: Iterable[float], tolerance: float = ROW_TOLERANCE_M) -> list[float]:
    """The spacings of consecutive window rows (sill levels clustered within ``tolerance``; rows with one window
    count too), only spacings of 1.8 - 4.5 m (a missed row would double the spacing)."""
    values = sorted(float(value) for value in levels if value is not None and math.isfinite(float(value)))
    if len(values) < 2:
        return []
    rows: list[list[float]] = [[values[0]]]
    for value in values[1:]:
        if value - rows[-1][-1] <= tolerance:
            rows[-1].append(value)
        else:
            rows.append([value])
    centres = [float(np.median(row)) for row in rows]
    return [round(b - a, 3) for a, b in zip(centres, centres[1:]) if 1.8 <= b - a <= 4.5]


def scale_check(model: Any, *, kind: str = "", detections: Iterable[dict[str, Any]] | None = None,
                warn: float = WARN) -> dict[str, Any]:
    """The scale check of an indoor plan or an outdoor scene (plus optional ``detections``); never raises."""
    try:
        if str(kind) == "indoor" or hasattr(model, "openings"):
            measurements = indoor_measurements(model)
        else:
            measurements = outdoor_measurements(model)
    except Exception as error:  # noqa: BLE001 - the review runs without the check
        return {"factor": None, "basis": {}, "warn": False, "text": f"scale check failed ({type(error).__name__})"}
    measurements += [dict(item) for item in detections or [] if isinstance(item, dict)]
    return evaluate(measurements, warn=warn)


__all__ = ["KNOWN", "evaluate", "factor_of", "indoor_measurements", "outdoor_measurements", "scale_check",
           "stair_measurements", "storey_spacings"]
