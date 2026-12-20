# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Ground-truth measurement metrics: loading, matching, outline and comparison registration (no pipeline)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from samcloud.bench.compare import compare_reports, format_table
from samcloud.bench.metrics_cleanliness import SPECS as CLEANLINESS_SPECS
from samcloud.bench.metrics_completeness import SPECS as COMPLETENESS_SPECS
from samcloud.bench.metrics_gt import (
    SPECS,
    gt_measure_metrics,
    gt_metrics_group,
    load_gt_measures,
    load_gt_outline,
    model_value_for,
    outline_metrics,
)


def _plan() -> dict:
    """Tiny square room: four exterior walls, one door, one living room."""
    return {
        "units_per_metre": 1.0,
        "floor_z": 0.0,
        "ceiling_z": 2.5,
        "walls": [
            {
                "id": "W1",
                "kind": "exterior",
                "centreline": [[0, 0], [4, 0]],
                "thickness_m": 0.21,
            },
            {
                "id": "W2",
                "kind": "exterior",
                "centreline": [[4, 0], [4, 3]],
                "thickness_m": 0.21,
            },
            {
                "id": "W3",
                "kind": "exterior",
                "centreline": [[4, 3], [0, 3]],
                "thickness_m": 0.21,
            },
            {
                "id": "W4",
                "kind": "exterior",
                "centreline": [[0, 3], [0, 0]],
                "thickness_m": 0.21,
            },
        ],
        "openings": [
            {
                "id": "O1",
                "kind": "door",
                "width_m": 0.88,
                "sill_m": 0.0,
                "head_m": 2.1,
                "center": [1.0, 0.0],
                "axis_angle": 0.0,
            }
        ],
        "rooms": [
            {
                "id": "R1",
                "name": "Living",
                "polygon": {"exterior": [[0, 0], [4, 0], [4, 3], [0, 3]], "holes": []},
                "area_m2": 12.0,
                "floor_z": None,
                "ceiling_z": None,
            }
        ],
        "furniture": [],
    }


def _write_measures(project, text: str) -> None:
    path = project / "reports" / "gt_measures.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_outline(project, data) -> None:
    path = project / "reports" / "gt_outline.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_measure_errors_match_model(tmp_path) -> None:
    _write_measures(
        tmp_path,
        "kind,element,value_m\nwall_thickness,W1,0.20\nopening_width,O1,0.90\n",
    )
    result = gt_measure_metrics(_plan(), tmp_path)
    level = result["level"]
    assert level["measure_matched_count"] == 2
    assert level["measure_rows"] == 2
    assert level["measure_error_mean_m"] == pytest.approx(0.015, abs=1e-9)
    assert level["measure_error_max_m"] == pytest.approx(0.02, abs=1e-9)
    assert all(row["status"] == "matched" for row in result["per_measure"])


def test_missing_file_is_absent_and_group_gated(tmp_path) -> None:
    assert gt_measure_metrics(_plan(), tmp_path) == {}

    ctx = SimpleNamespace(
        kind="indoor",
        plan=_plan(),
        project=tmp_path,
        bench_settings={"ground_truth": {"enabled": True}},
    )
    assert gt_metrics_group(ctx) == {}


def test_malformed_and_unknown_rows_are_skipped(tmp_path) -> None:
    # Alias headers (hint / value) exercise header normalisation.
    _write_measures(
        tmp_path,
        "kind,hint,value\n"
        "banana,X,1.0\n"
        "wall_thickness,W1,0.20\n"
        "opening_width,O1,not-a-number\n"
        ",O1,0.5\n",
    )
    rows = load_gt_measures(tmp_path)
    # The unknown kind is format-valid; the bad number and the empty kind are dropped.
    assert len(rows) == 2
    assert {row["kind"] for row in rows} == {"banana", "wall_thickness"}

    result = gt_measure_metrics(_plan(), tmp_path)
    level = result["level"]
    assert level["measure_rows"] == 2
    assert level["measure_matched_count"] == 1
    assert [item["kind"] for item in result["skipped"]] == ["banana"]
    statuses = {row["kind"]: row["status"] for row in result["per_measure"]}
    assert statuses["banana"] == "skipped"
    assert statuses["wall_thickness"] == "matched"


def test_outline_bare_list_and_object_wrapper(tmp_path) -> None:
    points = [[0, 0], [4, 0], [4, 3], [0, 3]]

    _write_outline(tmp_path, points)
    loaded = load_gt_outline(tmp_path)
    assert loaded == [[float(x), float(y)] for x, y in points]
    metrics = outline_metrics(_plan(), loaded)
    assert metrics["outline_points"] > 0
    assert metrics["outline_mean_m"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["outline_p90_m"] == pytest.approx(0.0, abs=1e-9)

    _write_outline(tmp_path, {"polygon": points})
    wrapped = load_gt_outline(tmp_path)
    assert wrapped == [[float(x), float(y)] for x, y in points]
    wrapped_metrics = outline_metrics(_plan(), wrapped)
    assert wrapped_metrics["outline_points"] > 0
    assert wrapped_metrics["outline_mean_m"] == pytest.approx(0.0, abs=1e-9)


def test_group_gating_and_prefixed_values(tmp_path) -> None:
    _write_measures(
        tmp_path,
        "kind,element,value_m\nwall_thickness,W1,0.20\nopening_width,O1,0.90\n",
    )
    _write_outline(tmp_path, [[0, 0], [4, 0], [4, 3], [0, 3]])

    disabled = SimpleNamespace(
        kind="indoor",
        plan=_plan(),
        project=tmp_path,
        bench_settings={"ground_truth": {"enabled": False}},
    )
    assert gt_metrics_group(disabled) == {}
    assert not hasattr(disabled, "gt_result")

    enabled = SimpleNamespace(
        kind="indoor",
        plan=_plan(),
        project=tmp_path,
        bench_settings={
            "ground_truth": {
                "enabled": True,
                "measures_file": "reports/gt_measures.csv",
                "outline_file": "reports/gt_outline.json",
            }
        },
    )
    values = gt_metrics_group(enabled)
    assert values
    assert all(name.startswith("gt.") for name in values)
    assert values["gt.measure_matched_count"] == 2
    assert values["gt.measure_error_mean_m"] == pytest.approx(0.015, abs=1e-9)
    assert values["gt.outline_points"] > 0
    assert enabled.gt_result["level"]["measure_matched_count"] == 2


def test_compare_registration_direction_and_table() -> None:
    specs = {spec.name: spec.to_dict() for spec in SPECS}
    name = "gt.measure_error_mean_m"

    def report(value: float) -> dict:
        return {"metric_specs": specs, "metrics": {name: value}}

    reference = report(0.020)
    better = compare_reports(reference, report(0.010))
    worse = compare_reports(reference, report(0.030))
    equal = compare_reports(reference, report(0.020))

    assert better.verdict == "BETTER"
    assert worse.verdict == "WORSE"
    assert equal.verdict == "EQUAL"

    table = format_table(better)
    assert "gt.measure_error_mean_m" in table
    assert "dir" in table
    assert "lower" in table


def test_model_value_unknown_kind_and_rect_dims() -> None:
    plan = _plan()
    assert model_value_for("banana", "W1", plan)[0] is None
    length, note = model_value_for("room_length", "R1", plan)
    width, _ = model_value_for("room_width", "R1", plan)
    assert note is None
    assert length == pytest.approx(4.0)
    assert width == pytest.approx(3.0)


def test_csv_header_element_room_hint_alias_resolves(tmp_path) -> None:
    # The brief names the literal header "element/room hint": slash + space must normalise to
    # the element_room_hint alias and resolve wall / opening / room hints.
    _write_measures(
        tmp_path,
        "kind,element/room hint,value_m\n"
        "wall_thickness,W1,0.20\n"
        "opening_width,O1,0.90\n"
        "room_area,Living,12.0\n",
    )
    rows = load_gt_measures(tmp_path)
    assert [row["hint"] for row in rows] == ["W1", "O1", "Living"]

    result = gt_measure_metrics(_plan(), tmp_path)
    level = result["level"]
    assert level["measure_rows"] == 3
    assert level["measure_matched_count"] == 3
    # model: W1 0.21 vs GT 0.20 (0.01), O1 0.88 vs GT 0.90 (0.02), Living 12.0 vs GT 12.0 (0.0)
    assert level["measure_error_mean_m"] == pytest.approx(0.01, abs=1e-9)
    assert level["measure_error_max_m"] == pytest.approx(0.02, abs=1e-9)
    assert all(row["status"] == "matched" for row in result["per_measure"])


def test_compare_reports_cleanliness_and_completeness_directions() -> None:
    specs = {
        spec.name: spec.to_dict() for spec in (*CLEANLINESS_SPECS, *COMPLETENESS_SPECS)
    }

    def report(metrics: dict[str, float]) -> dict:
        return {"metric_specs": specs, "metrics": metrics}

    # cleanliness (direction "lower"): fewer defects is BETTER, more is WORSE
    clean_ref = report({"cleanliness.duplicate_wall_pairs": 3.0})
    clean_better = compare_reports(
        clean_ref, report({"cleanliness.duplicate_wall_pairs": 1.0})
    )
    assert clean_better.verdict == "BETTER"
    assert (
        compare_reports(
            clean_ref, report({"cleanliness.duplicate_wall_pairs": 5.0})
        ).verdict
        == "WORSE"
    )
    assert (
        compare_reports(
            clean_ref, report({"cleanliness.duplicate_wall_pairs": 3.0})
        ).verdict
        == "EQUAL"
    )

    # completeness (direction "higher", tolerance 0.02): more coverage is BETTER
    comp_ref = report({"completeness.coverage_all": 0.70})
    comp_better = compare_reports(comp_ref, report({"completeness.coverage_all": 0.80}))
    assert comp_better.verdict == "BETTER"
    assert (
        compare_reports(comp_ref, report({"completeness.coverage_all": 0.60})).verdict
        == "WORSE"
    )
    # inside the 0.02 tolerance nothing moves
    assert (
        compare_reports(comp_ref, report({"completeness.coverage_all": 0.71})).verdict
        == "EQUAL"
    )

    clean_table = format_table(clean_better)
    assert "cleanliness.duplicate_wall_pairs" in clean_table
    assert "lower" in clean_table
    comp_table = format_table(comp_better)
    assert "completeness.coverage_all" in comp_table
    assert "higher" in comp_table


def test_compare_uses_module_specs_when_report_has_none() -> None:
    # A report written before the new group (or by a tool that omitted metric_specs) must still be judged with
    # the module's direction: fewer cleanliness defects is BETTER, more is WORSE.
    reference = {"metrics": {"cleanliness.duplicate_wall_pairs": 3.0}}
    better = compare_reports(
        reference, {"metrics": {"cleanliness.duplicate_wall_pairs": 1.0}}
    )
    worse = compare_reports(
        reference, {"metrics": {"cleanliness.duplicate_wall_pairs": 5.0}}
    )
    equal = compare_reports(
        reference, {"metrics": {"cleanliness.duplicate_wall_pairs": 3.0}}
    )
    assert better.verdict == "BETTER"
    assert worse.verdict == "WORSE"
    assert equal.verdict == "EQUAL"
    assert "lower" in format_table(better)
