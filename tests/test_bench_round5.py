# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tests of the P0.9 benchmark harness (synthetic, no pipeline / GPU)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from samcloud.bench import metrics_indoor
from samcloud.bench.compare import compare_reports, verdict_line
from samcloud.bench.measure import (
    REPO_ROOT,
    append_ledger,
    build_auto_dxf_command,
    build_overlay_from_sets,
    frame_offset_path,
    load_frame_offset,
    measure_project,
    parse_set_expression,
    prepare_overlay,
    regenerate,
    remeasure_labels,
    resolve_frame_offset,
    retarget_bench_las_info,
)
from samcloud.bench.metrics_drone import find_site_dxf
from samcloud.bench.registry import clear_registry, collect_metrics, register_metric
from samcloud.bench.setup import setup_shadow, validate_bench_name
from samcloud.core.configuration import load_yaml
from samcloud.core.configuration import load_yaml


@pytest.fixture
def workdir() -> Path:
    """A durable temp folder per test (the project's ``tmp_path`` fixture needs SAMCLOUD_TEST_WORKDIR)."""
    return Path(tempfile.mkdtemp(prefix="bench_round5_"))


def _wall() -> dict:
    return {
        "id": "W1",
        "kind": "exterior",
        "centreline": [[0.013, 0.017], [4.013, 0.017]],
        "thickness_m": 0.2,
        "face_a": [[0.013, 0.117], [4.013, 0.117]],
        "face_b": [[0.013, -0.083], [4.013, -0.083]],
    }


def _wall_points(wall: dict) -> np.ndarray:
    rows = [
        metrics_indoor.wall_face_samples(wall, faces=("face_a",)),
        metrics_indoor.wall_face_samples(wall, faces=("face_b",)),
    ]
    # deliberately off the 5 cm grid boundaries
    return np.vstack(rows) + np.array([0.003, -0.004])


def _furniture_points(footprint: list[list[float]]) -> np.ndarray:
    minx = min(point[0] for point in footprint)
    miny = min(point[1] for point in footprint)
    maxx = max(point[0] for point in footprint)
    maxy = max(point[1] for point in footprint)
    cells = 0.05
    xs = np.arange(minx + cells / 3.0, maxx, cells)
    ys = np.arange(miny + cells / 3.0, maxy, cells)
    centres = np.array([(x, y) for x in xs for y in ys])
    return np.vstack(
        [
            centres,
            centres + np.array([0.007, 0.003]),
            centres - np.array([0.006, 0.004]),
        ]
    )


def test_wall_face_fit_on_points_and_shifted() -> None:
    wall = _wall()
    fit = metrics_indoor.wall_face_fit([wall], _wall_points(wall))
    assert fit["wall_face_within10cm"] > 0.99
    assert fit["wall_face_within20cm"] > 0.99

    one_face = metrics_indoor.wall_face_samples(wall, faces=("face_a",)) + np.array(
        [0.003, -0.004]
    )
    shifted = metrics_indoor.wall_face_fit(
        [wall], one_face + np.array([0.0, 0.3]), faces=("face_a",)
    )
    assert shifted["wall_face_within10cm"] == 0.0
    assert shifted["wall_face_within20cm"] == 0.0


def test_furniture_iou_and_item_without_points() -> None:
    footprint = [[0.05, 0.05], [1.05, 0.05], [1.05, 1.05], [0.05, 1.05]]
    points = _furniture_points(footprint)
    one = metrics_indoor.furniture_metrics(
        [{"id": "F1", "label": "Box", "footprint": footprint}], points
    )
    assert one["furniture_iou"] > 0.95
    assert one["furniture_items_without_points_count"] == 0

    far = [[3.0, 3.0], [4.0, 3.0], [4.0, 4.0], [3.0, 4.0]]
    two = metrics_indoor.furniture_metrics(
        [
            {"id": "F1", "label": "Box", "footprint": footprint},
            {"id": "F2", "label": "Box", "footprint": far},
        ],
        points,
    )
    assert two["furniture_items_without_points_count"] == 1
    assert two["furniture_items_without_points"] == ["F2"]
    assert two["furniture_iou"] < 0.8


def test_kitchen_coverage() -> None:
    footprint = [[0.05, 0.05], [1.55, 0.05], [1.55, 0.75], [0.05, 0.75]]
    points = _furniture_points(footprint)
    result = metrics_indoor.kitchen_metrics(
        [
            {
                "id": "K1",
                "label": "Arbeitsplatte",
                "footprint": footprint,
                "fit": {"family": "worktop"},
            }
        ],
        points,
    )
    assert result["kitchen_footprint_area_m2"] > 0.5
    assert result["kitchen_coverage"] > 0.95


def _report(metrics: dict[str, float]) -> dict:
    return {
        "metrics": metrics,
        "metric_specs": {
            "wall_face_within20cm": {
                "direction": "higher",
                "tolerance": 0.02,
                "guard": True,
            },
            "scorecard_total": {"direction": "higher", "tolerance": 0.5, "guard": True},
            "dxf.counts.windows": {
                "direction": "higher",
                "tolerance": 0.10,
                "guard": True,
                "relative": True,
            },
        },
    }


def test_verdict_better_equal_worse() -> None:
    base = {
        "wall_face_within20cm": 0.75,
        "scorecard_total": 81.0,
        "dxf.counts.windows": 10.0,
    }
    equal = compare_reports(_report(base), _report(dict(base)))
    assert equal.verdict == "EQUAL"

    better = compare_reports(
        _report(base), _report(dict(base, wall_face_within20cm=0.80))
    )
    assert better.verdict == "BETTER"
    assert "wall_face_within20cm" in verdict_line(better)

    worse = compare_reports(_report(base), _report(dict(base, scorecard_total=80.0)))
    assert worse.verdict == "WORSE"
    assert "scorecard_total" in verdict_line(worse)

    count_drop = compare_reports(
        _report(base), _report(dict(base, **{"dxf.counts.windows": 8.0}))
    )
    assert count_drop.verdict == "WORSE"
    assert "windows" in verdict_line(count_drop)


def test_ledger_append(workdir) -> None:
    path = workdir / "reports" / "bench" / "ledger.jsonl"
    append_ledger(path, {"label": "a", "project": "p_bench"})
    append_ledger(path, {"label": "b", "project": "p_bench"})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["label"] for line in lines] == ["a", "b"]


def test_registry_hook() -> None:
    clear_registry()
    calls: list[int] = []

    @register_metric(
        "test.photo_realism", direction="higher", tolerance=0.01, guard=True
    )
    def _metric(ctx):
        calls.append(1)
        return 0.5

    @register_metric("test.broken", direction="lower")
    def _broken(ctx):
        raise RuntimeError("boom")

    values, specs, notes = collect_metrics(object())
    assert values == {"test.photo_realism": 0.5}
    assert specs["test.photo_realism"] == {
        "direction": "higher",
        "tolerance": 0.01,
        "guard": True,
        "relative": False,
        "label": "test.photo_realism",
    }
    assert len(calls) == 1
    assert any("test.broken failed" in note for note in notes)
    clear_registry()


def test_setup_refuses_non_bench(workdir) -> None:
    with pytest.raises(ValueError):
        validate_bench_name("test_home_v13_tag")
    source = workdir / "source"
    (source / "products").mkdir(parents=True)
    with pytest.raises(ValueError):
        setup_shadow(source, "plain_project", ab_root=workdir / "projects")
    assert not (workdir / "projects" / "plain_project").exists()

    projects = workdir / "projects"
    (projects / "test_home_v13_bench").mkdir(parents=True)
    with pytest.raises(ValueError):
        setup_shadow(source, "test_home_v13_bench", ab_root=projects)


def test_setup_creates_bench_shadow(workdir) -> None:
    source = workdir / "source"
    (source / "products").mkdir(parents=True)
    (source / "products" / "keep.txt").write_text("x", encoding="utf-8")
    info = setup_shadow(source, "tiny_bench", ab_root=workdir / "projects")
    assert info["status"] == "created"
    assert (workdir / "projects" / "tiny_bench" / "products" / "keep.txt").read_text(
        encoding="utf-8"
    ) == "x"
    assert (source / "products" / "keep.txt").read_text(encoding="utf-8") == "x"


def test_auto_dxf_command_modes(workdir) -> None:
    scripts = build_auto_dxf_command(workdir / "p_bench", "scripts")
    assert scripts[scripts.index("--ai-review") + 1] == "0"
    assert "--ai-provider" not in scripts
    ai = build_auto_dxf_command(
        workdir / "p_bench",
        "ai",
        project_override={"provider": "claude_code", "model": "m"},
    )
    assert ai[ai.index("--ai-review") + 1] == "1"
    assert ai[ai.index("--ai-provider") + 1] == "claude_code"
    assert ai[ai.index("--ai-model") + 1] == "m"


def test_find_site_dxf_ignores_paths_of_the_source(workdir) -> None:
    project = workdir / "p_bench"
    export = project / "products" / "dxf" / "export"
    export.mkdir(parents=True)
    local = export / "p_Site_clean.dxf"
    local.write_text("", encoding="utf-8")
    (export / "last_export.json").write_text(
        json.dumps({"files": [str(workdir / "outside" / "p_Site_clean.dxf")]}),
        encoding="utf-8",
    )
    assert find_site_dxf(project) == local


# ---------------------------------------------------------------------------
# round 5.2: --set / --overlay plumbing (synthetic, no pipeline, no GPU)
# ---------------------------------------------------------------------------

_SETS = [
    "bim_openings.classify.weak_door_needs_wall=true",
    "ortho_plan.walls.room_edge_flucht_m=0",
    "ortho_plan.indoor_builtin_fronts.stub_bridge_m=0",
]
_EXPECTED_OVERLAY = {
    "bim_openings": {"classify": {"weak_door_needs_wall": True}},
    "ortho_plan": {
        "walls": {"room_edge_flucht_m": 0},
        "indoor_builtin_fronts": {"stub_bridge_m": 0},
    },
}


def test_build_overlay_from_sets_parses_typed_values() -> None:
    built = build_overlay_from_sets(_SETS)
    assert built == _EXPECTED_OVERLAY
    # YAML-typed values, not strings
    assert built["bim_openings"]["classify"]["weak_door_needs_wall"] is True
    flucht = built["ortho_plan"]["walls"]["room_edge_flucht_m"]
    assert isinstance(flucht, int) and not isinstance(flucht, bool)


def test_parse_set_expression_rejects_invalid_expressions() -> None:
    for expr in ("no equals", "=1", "a..b"):
        with pytest.raises(ValueError):
            parse_set_expression(expr)


def test_build_overlay_from_sets_rejects_conflicting_paths() -> None:
    with pytest.raises(ValueError):
        build_overlay_from_sets(["a.b=1", "a.b.c=2"])
    with pytest.raises(ValueError):
        build_overlay_from_sets(["a.b.c=1", "a.b=2"])


def test_prepare_overlay_generates_yaml_outside_the_repo(workdir) -> None:
    assert prepare_overlay(None, []) is None

    manifest = prepare_overlay(sets=_SETS)
    assert manifest is not None
    path = Path(manifest["path"])
    assert manifest["generated"] is True
    assert manifest["sets"] == _SETS
    assert manifest["content"] == _EXPECTED_OVERLAY
    assert path.is_file()
    assert not path.is_relative_to(REPO_ROOT)
    assert load_yaml(path) == manifest["content"]

    # a base overlay file alone is used unchanged; with --set it is deep-merged
    base = workdir / "base_overlay.yml"
    base.write_text(
        yaml.safe_dump(
            {"ortho_plan": {"walls": {"room_edge_flucht_m": 0.9, "kept": 1}}}
        ),
        encoding="utf-8",
    )
    only_base = prepare_overlay(base)
    assert only_base is not None
    assert only_base["generated"] is False and only_base["sets"] == []
    assert only_base["path"] == str(base.resolve())
    assert only_base["content"] == {
        "ortho_plan": {"walls": {"room_edge_flucht_m": 0.9, "kept": 1}}
    }

    merged = prepare_overlay(base, ["ortho_plan.walls.room_edge_flucht_m=0"])
    assert merged is not None
    assert merged["generated"] is True
    assert merged["content"] == {
        "ortho_plan": {"walls": {"room_edge_flucht_m": 0, "kept": 1}}
    }
    assert Path(merged["path"]) != base.resolve()
    assert load_yaml(Path(merged["path"])) == merged["content"]

    with pytest.raises(FileNotFoundError):
        prepare_overlay(workdir / "missing.yml")


def test_measure_project_records_overlay_in_report_and_ledger(
    workdir, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = workdir / "tiny_bench"
    project.mkdir(parents=True)
    (project / "project.samcloud.yml").write_text(
        "settings:\n  classification:\n    class_set: indoor\n", encoding="utf-8"
    )

    def _no_point_data(*args, **kwargs):
        raise RuntimeError("synthetic project: no point data")

    monkeypatch.setattr(metrics_indoor, "load_indoor_plan", _no_point_data)
    try:
        from samcloud.assistant import quality as quality_module

        monkeypatch.setattr(
            quality_module, "compute_scorecard", lambda *args, **kwargs: None
        )
    except (
        ImportError
    ):  # pragma: no cover - measure_project guards the scorecard itself
        pass

    ledger = workdir / "ledger.jsonl"
    payload = measure_project(
        project,
        label="overlay_probe",
        mode="measure",
        write=True,
        repo_root=workdir,
        ledger=ledger,
        sets=_SETS,
    )
    assert payload["kind"] == "indoor"
    assert payload["overlay"]["content"] == _EXPECTED_OVERLAY
    assert payload["overlay"]["generated"] is True
    assert payload["overlay"]["sets"] == _SETS
    assert Path(payload["overlay"]["path"]).is_file()

    report = json.loads(
        (project / "reports" / "bench" / "overlay_probe.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["overlay"]["content"] == _EXPECTED_OVERLAY

    lines = ledger.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["label"] == "overlay_probe"
    assert record["overlay"]["content"] == _EXPECTED_OVERLAY

    # without an overlay request the key stays present as None
    plain = measure_project(
        project, label="plain_probe", mode="measure", write=False, repo_root=workdir
    )
    assert plain["overlay"] is None


# ---------------------------------------------------------------------------
# P0.9d: one stable cloud-to-plan offset per bench project
# ---------------------------------------------------------------------------


def _identity_frame_plan(origin: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict:
    return {
        "frame": {
            "origin": list(origin),
            "rotation": np.eye(3).tolist(),
            "scale_factor": 1.0,
        },
        "walls": [_wall()],
        "furniture": [],
    }


def _synthetic_indoor_cloud(plan: dict) -> tuple[np.ndarray, np.ndarray]:
    wall = plan["walls"][0]
    xy = metrics_indoor.wall_face_samples(wall)
    points = np.column_stack([xy, np.full(len(xy), 1.0)])
    classes = np.full(len(xy), metrics_indoor.WALL_CLASS, dtype=np.uint8)
    return points, classes


def _make_indoor_bench(root: Path) -> Path:
    project = root / "tiny_bench"
    project.mkdir(parents=True)
    (project / "project.samcloud.yml").write_text(
        "settings:\n  classification:\n    class_set: indoor\n", encoding="utf-8"
    )
    return project


def _patch_indoor_loaders(
    monkeypatch: pytest.MonkeyPatch,
    plan: dict,
    points: np.ndarray,
    classes: np.ndarray,
) -> None:
    monkeypatch.setattr(
        metrics_indoor, "load_indoor_plan", lambda *args, **kwargs: (plan, "level_1")
    )
    monkeypatch.setattr(
        metrics_indoor,
        "load_classified_points",
        lambda *args, **kwargs: (points, classes),
    )
    monkeypatch.setattr(
        metrics_indoor, "load_alignment_rotation", lambda *args, **kwargs: np.eye(3)
    )
    try:
        from samcloud.assistant import quality as quality_module

        monkeypatch.setattr(
            quality_module, "compute_scorecard", lambda *args, **kwargs: None
        )
    except (
        ImportError
    ):  # pragma: no cover - scorecard import is optional for the harness
        pass


def test_offset_from_plan_frame_is_exact_and_rejects_unsupported_frames() -> None:
    plan = _identity_frame_plan(origin=(-7.0, -9.0, 0.0))
    assert metrics_indoor.offset_from_plan_frame(plan) == pytest.approx((7.0, 9.0))

    # a real rotation is applied exactly when the loader rotation is known
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rotated = {
        "frame": {
            "origin": [1.0, 2.0, 3.0],
            "rotation": rotation.tolist(),
            "scale_factor": 1.0,
        },
        "walls": [_wall()],
    }
    expected = (-np.array([1.0, 2.0, 3.0])) @ rotation.T
    assert metrics_indoor.offset_from_plan_frame(
        rotated, applied_rotation=rotation
    ) == pytest.approx(expected[:2])
    # without a known loader rotation a non-identity frame cannot be a pure translation
    assert metrics_indoor.offset_from_plan_frame(rotated) is None

    # no frame metadata -> estimation fallback
    assert metrics_indoor.offset_from_plan_frame({"walls": [_wall()]}) is None
    # a non-unit scale is not a pure translation of the loader's rotated cloud
    scaled = _identity_frame_plan()
    scaled["frame"]["scale_factor"] = 2.0
    assert metrics_indoor.offset_from_plan_frame(scaled) is None
    # a loader rotation that differs from the plan frame cannot be expressed as a translation
    assert (
        metrics_indoor.offset_from_plan_frame(plan, applied_rotation=np.eye(3) * 0.0)
        is None
    )


def test_frame_offset_stored_once_reused_and_refit(
    workdir, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = workdir / "tiny_bench"
    project.mkdir()

    def _no_estimate(*args, **kwargs):
        raise AssertionError(
            "estimation must not run when the plan frame is known exactly"
        )

    monkeypatch.setattr(metrics_indoor, "estimate_offset", _no_estimate)

    plan = _identity_frame_plan(origin=(-7.0, -9.0, 0.0))
    first = resolve_frame_offset(
        project, plan=plan, wall_points=np.zeros((0, 2)), write=True
    )
    assert first["source"] == "frame"
    assert first["offset"] == pytest.approx([7.0, 9.0])
    assert frame_offset_path(project).is_file()
    assert load_frame_offset(project)["offset"] == pytest.approx([7.0, 9.0])

    # an existing file wins over the current plan frame: the offset is stable per project
    changed = _identity_frame_plan(origin=(-8.0, -9.0, 0.0))
    reused = resolve_frame_offset(
        project, plan=changed, wall_points=np.zeros((0, 2)), write=True
    )
    assert reused["offset"] == pytest.approx([7.0, 9.0])
    assert reused["frame_matches_current"] is False

    # --refit-offset recomputes deliberately
    refit = resolve_frame_offset(
        project,
        plan=changed,
        wall_points=np.zeros((0, 2)),
        refit_offset=True,
        write=True,
    )
    assert refit["source"] == "frame"
    assert refit["offset"] == pytest.approx([8.0, 9.0])
    assert load_frame_offset(project)["offset"] == pytest.approx([8.0, 9.0])

    # plans without frame metadata fall back to the nearest-point estimate
    monkeypatch.setattr(
        metrics_indoor, "estimate_offset", lambda *args, **kwargs: (1.5, 2.5)
    )
    legacy = workdir / "legacy_bench"
    legacy.mkdir()
    estimated = resolve_frame_offset(
        legacy,
        plan={"walls": [_wall()]},
        wall_points=np.zeros((0, 2)),
        write=True,
    )
    assert estimated["source"] == "estimated"
    assert estimated["offset"] == pytest.approx([1.5, 2.5])

    # a valid-JSON non-object offset file is treated as missing and replaced
    corrupt = workdir / "corrupt_bench"
    corrupt.mkdir()
    frame_offset_path(corrupt).parent.mkdir(parents=True)
    frame_offset_path(corrupt).write_text("[]", encoding="utf-8")
    assert load_frame_offset(corrupt) is None
    repaired = resolve_frame_offset(
        corrupt, plan=plan, wall_points=np.zeros((0, 2)), write=True
    )
    assert repaired["source"] == "frame"
    assert repaired["offset"] == pytest.approx([7.0, 9.0])


def test_measure_report_contains_offset_and_remeasure_skips_missing_outputs(
    workdir, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_indoor_bench(workdir)
    plan = _identity_frame_plan()
    points, classes = _synthetic_indoor_cloud(plan)
    _patch_indoor_loaders(monkeypatch, plan, points, classes)

    payload = measure_project(
        project,
        label="probe",
        mode="measure",
        write=True,
        repo_root=workdir,
        photos=False,
    )
    assert payload["frame_offset"]["source"] == "frame"
    assert payload["frame_offset"]["offset"] == pytest.approx([0.0, 0.0])
    assert payload["details"]["offset"] == pytest.approx([0.0, 0.0])
    report = json.loads(
        (project / "reports" / "bench" / "probe.json").read_text(encoding="utf-8")
    )
    assert report["frame_offset"]["offset"] == pytest.approx([0.0, 0.0])
    assert report["details"]["offset"] == pytest.approx([0.0, 0.0])
    assert isinstance(report["details"].get("plan_sha256"), str)
    assert (
        project / "reports" / "bench" / "snapshots" / "probe" / "plan_model.json"
    ).is_file()

    # a stored snapshot is replayed with the stored (fixed) offset
    measured = remeasure_labels(project, ["probe"], repo_root=workdir)
    assert measured[0]["status"] == "measured"
    assert measured[0]["output_source"].startswith("snapshot:")
    assert measured[0]["metrics"]["wall_face_within10cm"] > 0.9
    assert (project / "reports" / "bench" / "probe.remeasured.json").is_file()

    # a label without a report and a label whose output was overwritten are skipped
    missing = remeasure_labels(project, ["missing"], repo_root=workdir)
    assert missing[0]["status"] == "skipped"
    (project / "reports" / "bench" / "stale.json").write_text(
        json.dumps(
            {"kind": "indoor", "element_counts": {"walls_total": 999}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    stale = remeasure_labels(project, ["stale"], repo_root=workdir)
    assert stale[0]["status"] == "skipped"
    assert "do not match" in stale[0]["reason"]

    # valid JSON that is not an object is skipped, not a crash
    (project / "reports" / "bench" / "bad.json").write_text("[]", encoding="utf-8")
    bad = remeasure_labels(project, ["bad"], repo_root=workdir)
    assert bad[0]["status"] == "skipped"
    assert "not a JSON object" in bad[0]["reason"]

    # legacy report without a snapshot: current outputs match the stored counts, so it is measured
    legacy_report = {
        "kind": "indoor",
        "element_counts": metrics_indoor.element_counts(plan),
        "details": {"per_wall": []},
    }
    (project / "reports" / "bench" / "legacy.json").write_text(
        json.dumps(legacy_report, ensure_ascii=False), encoding="utf-8"
    )
    legacy = remeasure_labels(project, ["legacy"], repo_root=workdir)
    assert legacy[0]["status"] == "measured"
    assert legacy[0]["output_source"].startswith("current products/dxf")
    # a heuristic match is not pinned as a snapshot
    assert not (
        project / "reports" / "bench" / "snapshots" / "legacy" / "plan_model.json"
    ).is_file()

    # malformed "details" in a stored report must not crash the batch
    (project / "reports" / "bench" / "bad_details.json").write_text(
        json.dumps(
            {
                "kind": "indoor",
                "element_counts": metrics_indoor.element_counts(plan),
                "details": "not-a-dict",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    bad_details = remeasure_labels(project, ["bad_details"], repo_root=workdir)
    assert bad_details[0]["status"] == "measured"

    # --refit-offset updates the stored file and the next report records the new value
    refit_plan = _identity_frame_plan(origin=(-1.0, -2.0, 0.0))
    _patch_indoor_loaders(monkeypatch, refit_plan, points, classes)
    refit_payload = measure_project(
        project,
        label="probe_refit",
        mode="measure",
        write=True,
        repo_root=workdir,
        photos=False,
        refit_offset=True,
    )
    assert refit_payload["frame_offset"]["offset"] == pytest.approx([1.0, 2.0])
    assert load_frame_offset(project)["offset"] == pytest.approx([1.0, 2.0])


def test_bench_module_and_wrapper_help() -> None:
    module = subprocess.run(
        [sys.executable, "-m", "samcloud.bench", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert module.returncode == 0, module.stderr
    assert "--overlay" in module.stdout
    assert "--set" in module.stdout
    assert "--refit-offset" in module.stdout
    assert "--remeasure" in module.stdout

    wrapper = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "bench_round5.py"), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert wrapper.returncode == 0, wrapper.stderr
    assert "--overlay" in wrapper.stdout
    assert "--set" in wrapper.stdout
    assert "--refit-offset" in wrapper.stdout
    assert "--remeasure" in wrapper.stdout


def test_retarget_bench_las_info_only_rewrites_the_bench(workdir) -> None:
    source = workdir / "src_prod"
    (source / "products" / "classified").mkdir(parents=True)
    (source / "products" / "dxf").mkdir(parents=True)
    source_cloud = source / "products" / "classified" / "classified.ply"
    source_cloud.write_bytes(b"ply\nsource\n")
    source_info = source / "products" / "dxf" / "las_info.json"
    source_payload = {
        "las_path": str(source_cloud),
        "scale": 1000,
        "offset": [1.0, 2.0, 3.0],
    }
    source_info.write_text(json.dumps(source_payload), encoding="utf-8")
    source_bytes = source_info.read_bytes()

    bench = workdir / "tiny_bench"
    (bench / "products" / "classified").mkdir(parents=True)
    (bench / "products" / "dxf").mkdir(parents=True)
    bench_cloud = bench / "products" / "classified" / "classified.ply"
    bench_cloud.write_bytes(b"ply\nbench\n")
    bench_info = bench / "products" / "dxf" / "las_info.json"
    bench_info.write_text(json.dumps(dict(source_payload)), encoding="utf-8")

    assert retarget_bench_las_info(bench) == bench_info
    rewritten = json.loads(bench_info.read_text(encoding="utf-8"))
    assert rewritten["las_path"] == str(bench_cloud.resolve())
    assert rewritten["scale"] == 1000
    assert rewritten["offset"] == [1.0, 2.0, 3.0]
    # the source project is never written
    assert source_info.read_bytes() == source_bytes
    # an already-correct path and a non-bench folder are no-ops
    assert retarget_bench_las_info(bench) is None
    assert retarget_bench_las_info(source) is None
    assert source_info.read_bytes() == source_bytes

    missing_cloud = workdir / "nocloud_bench"
    (missing_cloud / "products" / "dxf").mkdir(parents=True)
    (missing_cloud / "products" / "dxf" / "las_info.json").write_text(
        json.dumps(source_payload), encoding="utf-8"
    )
    assert retarget_bench_las_info(missing_cloud) is None

    missing_info = workdir / "noinfo_bench"
    (missing_info / "products" / "classified").mkdir(parents=True)
    (missing_info / "products" / "classified" / "classified.ply").write_bytes(b"ply\n")
    assert retarget_bench_las_info(missing_info) is None


def test_regenerate_exports_overlay_env(
    workdir, monkeypatch: pytest.MonkeyPatch
) -> None:
    import samcloud.bench.measure as measure_module

    fake_bench = workdir / "fake_bench"
    (fake_bench / "products").mkdir(parents=True)
    overlay_file = workdir / "overlay.yml"
    overlay_file.write_text(
        yaml.safe_dump({"ortho_plan": {"walls": {"room_edge_flucht_m": 0}}}),
        encoding="utf-8",
    )

    captured: list[dict] = []

    def fake_run(command, **kwargs):
        captured.append(kwargs.get("env"))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(measure_module.subprocess, "run", fake_run)
    monkeypatch.delenv("SAMCLOUD_CONFIG_OVERLAY", raising=False)

    record = regenerate(fake_bench, "scripts", overlay=overlay_file)
    assert record["returncode"] == 0
    assert record["auto_dxf"] is None
    assert record["command"][record["command"].index("--ai-review") + 1] == "0"
    assert captured[-1]["SAMCLOUD_CONFIG_OVERLAY"] == str(overlay_file)

    regenerate(fake_bench, "scripts")
    assert "SAMCLOUD_CONFIG_OVERLAY" not in captured[-1]


# ---------------------------------------------------------------------------
# round 5.3: --source/--name shadows, drone environment CAD dispatch and the
#            BENCH_DRONE_CAD_RESULT sentinel (synthetic, no pipeline, no GPU)
# ---------------------------------------------------------------------------

import hashlib  # noqa: E402  (kept next to the section that needs it)

import samcloud.bench.measure as measure  # noqa: E402
from samcloud.bench import cli as bench_cli  # noqa: E402
from samcloud.bench import drone_cad  # noqa: E402

#: The environment checkpoints ``measure.uses_environment_cad`` requires (mirrors the production tuple).
_ENVIRONMENT_CHECKPOINTS = (
    "load.pkl",
    "semantics.pkl",
    "terrain.pkl",
    "vegetation.pkl",
    "pavement.pkl",
    "tin.pkl",
    "site.pkl",
)

_DRONE_OVERLAY = {
    "drone_outdoor": {
        "buildings": {
            "footprint": {
                "method": "facade_arrangement",
                # a marker that cannot collide with the shipped config: it proves the merge happened
                "bench_probe_marker": 42,
            }
        }
    }
}


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    """relative posix path -> (size, sha256) for every file below ``root`` (content + inventory)."""
    snapshot: dict[str, tuple[int, str]] = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            snapshot[path.relative_to(root).as_posix()] = (
                len(data),
                hashlib.sha256(data).hexdigest(),
            )
    return snapshot


def _json_documents(text: str) -> list[object]:
    """Every concatenated JSON document printed on ``text`` (``create_shadow`` logs one, the CLI another)."""
    decoder = json.JSONDecoder()
    documents: list[object] = []
    index = 0
    while index < len(text):
        while index < len(text) and text[index] in " \r\n\t":
            index += 1
        if index >= len(text):
            break
        document, index = decoder.raw_decode(text, index)
        documents.append(document)
    return documents


def _write_project_yaml(project: Path, class_set: str) -> Path:
    project.mkdir(parents=True, exist_ok=True)
    (project / "project.samcloud.yml").write_text(
        yaml.safe_dump({"settings": {"classification": {"class_set": class_set}}}),
        encoding="utf-8",
    )
    return project


def _make_drone_project(
    root: Path,
    name: str,
    *,
    omit: tuple[str, ...] = (),
    with_state: bool = True,
) -> Path:
    """A synthetic outdoor project with ``products/environment`` (+ cache checkpoints)."""
    project = _write_project_yaml(root / name, "outdoor")
    environment = project / "products" / "environment"
    cache = environment / "cache"
    cache.mkdir(parents=True)
    if with_state:
        (environment / "state.json").write_text("{}", encoding="utf-8")
    for checkpoint in _ENVIRONMENT_CHECKPOINTS:
        if checkpoint not in omit:
            (cache / checkpoint).write_bytes(b"checkpoint")
    return project


def _make_source_project(root: Path, name: str) -> tuple[Path, Path, dict]:
    """A synthetic source project with a classified cloud, a cached ``las_info.json`` and two extra files."""
    source = root / name
    (source / "products" / "classified").mkdir(parents=True)
    (source / "products" / "dxf").mkdir(parents=True)
    (source / "inputs").mkdir(parents=True)
    cloud = source / "products" / "classified" / "classified.ply"
    cloud.write_bytes(b"ply\nsource-cloud\n")
    info = source / "products" / "dxf" / "las_info.json"
    payload = {"las_path": str(cloud), "scale": 1000, "offset": [1.0, 2.0, 3.0]}
    info.write_text(json.dumps(payload), encoding="utf-8")
    # ``inputs/**`` is hard-linked by create_shadow, the note is copied: both must stay untouched
    (source / "inputs" / "raw.txt").write_bytes(b"raw-input-bytes")
    (source / "notes.txt").write_bytes(b"top-level-note")
    return source, info, payload


def test_cli_setup_source_name_shadows_without_touching_the_source(
    workdir, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    projects = workdir / "projects"
    source, source_info, source_payload = _make_source_project(projects, "src_tag")
    before = _snapshot_tree(source)
    monkeypatch.setattr(bench_cli, "REPO_ROOT", workdir)

    # a bare folder name is resolved below <REPO_ROOT>/projects
    assert (
        bench_cli.main(["--setup", "--source", "src_tag", "--name", "tiny_bench"]) == 0
    )
    created = _json_documents(capsys.readouterr().out)[-1]
    assert isinstance(created, dict)
    assert created["status"] == "created"

    shadow = projects / "tiny_bench"
    assert shadow.is_dir()
    assert (shadow / "shadow.json").is_file()
    assert (shadow / "_shadow_original_manifest.json").is_file()
    assert (shadow / "products" / "classified" / "classified.ply").read_bytes() == (
        b"ply\nsource-cloud\n"
    )
    assert (shadow / "inputs" / "raw.txt").read_bytes() == b"raw-input-bytes"
    assert (shadow / "notes.txt").read_bytes() == b"top-level-note"

    # the shadow's cached las_info points into the shadow, never back into the source
    shadow_info_path = shadow / "products" / "dxf" / "las_info.json"
    shadow_info = json.loads(shadow_info_path.read_text(encoding="utf-8"))
    retargeted = Path(shadow_info["las_path"]).resolve()
    classified_dir = (shadow / "products" / "classified").resolve()
    assert retargeted.parent == classified_dir
    assert retargeted.is_relative_to(classified_dir)
    assert not retargeted.is_relative_to(source.resolve())
    assert (
        retargeted == (shadow / "products" / "classified" / "classified.ply").resolve()
    )
    assert shadow_info["scale"] == 1000
    assert shadow_info["offset"] == [1.0, 2.0, 3.0]
    assert Path(str(created["las_info"])).resolve() == shadow_info_path.resolve()

    # the source is byte-identical (content *and* inventory) after the creation
    assert _snapshot_tree(source) == before
    assert json.loads(source_info.read_text(encoding="utf-8")) == source_payload

    # a second call is a no-op "present" and still leaves the source alone
    assert (
        bench_cli.main(["--setup", "--source", "src_tag", "--name", "tiny_bench"]) == 0
    )
    present = _json_documents(capsys.readouterr().out)[-1]
    assert isinstance(present, dict)
    assert present["status"] == "present"
    assert present["las_info"] is None  # already retargeted: nothing was rewritten
    assert _snapshot_tree(source) == before

    # --source also accepts a path, and still never writes the source
    assert (
        bench_cli.main(["--setup", "--source", str(source), "--name", "tiny2_bench"])
        == 0
    )
    second = _json_documents(capsys.readouterr().out)[-1]
    assert isinstance(second, dict)
    assert second["status"] == "created"
    assert (
        projects / "tiny2_bench" / "products" / "classified" / "classified.ply"
    ).is_file()
    assert _snapshot_tree(source) == before


def test_validate_bench_name_rejects_unsafe_names() -> None:
    assert validate_bench_name("tiny_bench") == "tiny_bench"
    for bad in (
        "plain",  # no _bench suffix
        "a/b_bench",  # forward slash
        "a\\b_bench",  # backslash
        "x_bench/y",  # separator after the suffix
        "_bench",  # must start with an alphanumeric
        "",
        "  ",
    ):
        with pytest.raises(ValueError):
            validate_bench_name(bad)


def test_cli_setup_rejects_bad_names_and_partial_arguments(
    workdir, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    projects = workdir / "projects"
    projects.mkdir(parents=True)
    monkeypatch.setattr(bench_cli, "REPO_ROOT", workdir)

    stderr_by_argv: dict[tuple[str, ...], str] = {}
    for argv in (
        ["--setup", "--source", "src_tag", "--name", "plain"],
        ["--setup", "--source", "src_tag", "--name", "a/b_bench"],
        ["--setup", "--source", "src_tag", "--name", "a\\b_bench"],
        ["--setup", "--source", "src_tag"],  # --name missing
        ["--setup", "--name", "tiny_bench"],  # --source missing
        ["--source", "src_tag", "--name", "tiny_bench"],  # --setup missing
        ["--source", "src_tag"],
        ["--name", "tiny_bench"],
        # the name is validated before the source is resolved: 2, not the source_missing 1
        ["--setup", "--source", "missing", "--name", "plain"],
    ):
        capsys.readouterr()
        assert bench_cli.main(argv) == 2, argv
        stderr_by_argv[tuple(argv)] = capsys.readouterr().err
        assert sorted(path.name for path in projects.iterdir()) == [], argv

    assert (
        "must end with '_bench'"
        in stderr_by_argv[("--setup", "--source", "src_tag", "--name", "plain")]
    )
    assert (
        "must end with '_bench'"
        in stderr_by_argv[("--setup", "--source", "missing", "--name", "plain")]
    )
    assert (
        "--source and --name must be used together with --setup"
        in stderr_by_argv[("--setup", "--source", "src_tag")]
    )
    assert (
        "--source and --name must be used together with --setup"
        in stderr_by_argv[("--setup", "--name", "tiny_bench")]
    )
    assert (
        "--source/--name require --setup"
        in stderr_by_argv[("--source", "src_tag", "--name", "tiny_bench")]
    )


def test_cli_setup_missing_source_reports_source_missing(
    workdir, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    projects = workdir / "projects"
    projects.mkdir(parents=True)
    monkeypatch.setattr(bench_cli, "REPO_ROOT", workdir)

    assert bench_cli.main(["--setup", "--source", "missing", "--name", "x_bench"]) == 1
    captured = capsys.readouterr()
    assert "source_missing" in captured.out
    payload = _json_documents(captured.out)[-1]
    assert isinstance(payload, dict)
    assert payload["status"] == "source_missing"
    assert Path(str(payload["source"])).name == "missing"
    assert Path(str(payload["shadow"])).name == "x_bench"
    assert sorted(path.name for path in projects.iterdir()) == []


def test_uses_environment_cad_needs_drone_state_and_every_checkpoint(workdir) -> None:
    assert (
        measure.uses_environment_cad(_make_drone_project(workdir, "full_bench")) is True
    )

    # one missing checkpoint is enough to stay on the legacy path
    for omitted in ("tin.pkl", "site.pkl", "load.pkl"):
        partial = _make_drone_project(
            workdir, f"partial_{Path(omitted).stem}_bench", omit=(omitted,)
        )
        assert measure.uses_environment_cad(partial) is False, omitted

    # a drone without state.json / without the environment folder is not a candidate either
    assert (
        measure.uses_environment_cad(
            _make_drone_project(workdir, "nostate_bench", with_state=False)
        )
        is False
    )
    bare_drone = _write_project_yaml(workdir / "bare_bench", "outdoor")
    assert measure.uses_environment_cad(bare_drone) is False

    # indoor projects and unreadable/missing paths return False and never raise
    indoor = _write_project_yaml(workdir / "indoor_bench", "indoor")
    assert measure.project_kind(indoor) == "indoor"
    assert measure.uses_environment_cad(indoor) is False
    assert measure.uses_environment_cad(workdir / "does_not_exist_bench") is False


def test_build_drone_cad_command_modes(workdir) -> None:
    project = workdir / "p_bench"
    scripts = measure.build_drone_cad_command(project, "scripts")
    assert scripts[scripts.index("-m") + 1] == "samcloud.bench.drone_cad"
    assert scripts[scripts.index("--project") + 1] == str(project)
    assert scripts[scripts.index("--steps") + 1] == measure.DRONE_STEPS
    assert "--cad-only" in scripts
    assert scripts[scripts.index("--ai-review") + 1] == "0"
    assert "--ai-provider" not in scripts and "--ai-model" not in scripts

    ai = measure.build_drone_cad_command(
        project, "ai", project_override={"provider": "claude_code", "model": "m"}
    )
    assert ai[ai.index("-m") + 1] == "samcloud.bench.drone_cad"
    assert ai[ai.index("--ai-review") + 1] == "1"
    assert "--cad-only" not in ai
    assert ai[ai.index("--ai-provider") + 1] == "claude_code"
    assert ai[ai.index("--ai-model") + 1] == "m"

    with pytest.raises(ValueError):
        measure.build_drone_cad_command(project, "measure")


def test_regenerate_uses_drone_cad_and_maps_the_sentinel(
    workdir, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_drone_project(workdir, "drone_bench")
    assert measure.uses_environment_cad(project) is True
    overlay_file = workdir / "overlay_drone.yml"
    overlay_file.write_text(yaml.safe_dump(_DRONE_OVERLAY), encoding="utf-8")

    payload = {
        "completed": True,
        "steps": {
            "export": {"status": "done", "seconds": 1.0, "error": None},
            "qa": {"status": "done", "seconds": 0.5, "error": None},
        },
        "out_dir": str(workdir / "out"),
        "failed_steps": [],
        "errors": {},
        "config_overlay": str(overlay_file),
    }
    captured: list[dict] = []

    def fake_run(command, **kwargs):
        captured.append(
            {"argv": list(command), "env": kwargs.get("env"), "cwd": kwargs.get("cwd")}
        )
        return SimpleNamespace(
            returncode=0,
            stdout=(
                drone_cad.RESULT_PREFIX
                + json.dumps(payload)
                + "\n"
                + json.dumps(payload, indent=2)
                + "\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(measure.subprocess, "run", fake_run)
    monkeypatch.delenv("SAMCLOUD_CONFIG_OVERLAY", raising=False)

    record = measure.regenerate(
        project, "scripts", repo_root=workdir, overlay=overlay_file
    )
    expected_argv = measure.build_drone_cad_command(project, "scripts")
    assert captured[-1]["argv"] == expected_argv
    assert "samcloud.bench.drone_cad" in captured[-1]["argv"]
    assert "samcloud.engine.auto_dxf" not in captured[-1]["argv"]
    assert record["command"] == expected_argv
    assert captured[-1]["cwd"] == str(workdir)
    assert captured[-1]["env"]["SAMCLOUD_CONFIG_OVERLAY"] == str(overlay_file)
    assert record["returncode"] == 0
    assert record["auto_dxf"]["status"] == "completed"
    assert record["auto_dxf"]["mode"] == "environment"
    assert record["auto_dxf"]["steps"] == payload["steps"]
    assert record["environment"]["completed"] is True
    assert record["environment"] == payload


def test_regenerate_drone_cad_without_the_sentinel_is_reported_failed(
    workdir, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_drone_project(workdir, "drone_bench")
    captured: list[dict] = []

    def fake_run(command, **kwargs):
        captured.append({"argv": list(command), "env": kwargs.get("env")})
        return SimpleNamespace(
            returncode=1, stdout="noise without a result line\n", stderr="boom"
        )

    monkeypatch.setattr(measure.subprocess, "run", fake_run)
    monkeypatch.delenv("SAMCLOUD_CONFIG_OVERLAY", raising=False)

    record = measure.regenerate(project, "scripts", repo_root=workdir)
    assert captured[-1]["argv"] == measure.build_drone_cad_command(project, "scripts")
    assert "SAMCLOUD_CONFIG_OVERLAY" not in captured[-1]["env"]
    assert record["returncode"] == 1
    assert record["auto_dxf"]["status"] == "failed"
    assert record["auto_dxf"]["mode"] == "environment"
    assert drone_cad.RESULT_PREFIX.strip() in record["auto_dxf"]["reason"]
    assert "environment" not in record

    # a sentinel whose JSON says "not completed" is failed too, but keeps the payload
    def fake_incomplete(command, **kwargs):
        captured.append({"argv": list(command), "env": kwargs.get("env")})
        return SimpleNamespace(
            returncode=0,
            stdout=drone_cad.RESULT_PREFIX
            + json.dumps(
                {
                    "completed": False,
                    "steps": {"export": {"status": "done"}, "qa": {"status": "failed"}},
                    "failed_steps": ["qa"],
                }
            )
            + "\n",
            stderr="",
        )

    monkeypatch.setattr(measure.subprocess, "run", fake_incomplete)
    incomplete = measure.regenerate(project, "scripts", repo_root=workdir)
    assert incomplete["auto_dxf"]["status"] == "failed"
    assert incomplete["auto_dxf"]["mode"] == "environment"
    assert incomplete["environment"]["completed"] is False
    assert incomplete["environment"]["failed_steps"] == ["qa"]


def test_regenerate_keeps_legacy_auto_dxf_without_environment_checkpoints(
    workdir, monkeypatch: pytest.MonkeyPatch
) -> None:
    indoor = _write_project_yaml(workdir / "indoor_bench", "indoor")
    drone_without_cache = _write_project_yaml(
        workdir / "drone_nocache_bench", "outdoor"
    )
    captured: list[dict] = []

    def fake_run(command, **kwargs):
        captured.append({"argv": list(command), "env": kwargs.get("env")})
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(measure.subprocess, "run", fake_run)

    for project in (indoor, drone_without_cache):
        assert measure.uses_environment_cad(project) is False
        record = measure.regenerate(project, "scripts", repo_root=workdir)
        argv = captured[-1]["argv"]
        assert argv[argv.index("-m") + 1] == "samcloud.engine.auto_dxf"
        assert argv == measure.build_auto_dxf_command(project, "scripts")
        assert argv[argv.index("--ai-review") + 1] == "0"
        assert record["returncode"] == 0
        assert (
            record["auto_dxf"] is None
        )  # no reports/auto_dxf.json in the synthetic project
        assert "environment" not in record


def test_run_drone_cad_summarises_the_environment_steps(
    workdir, monkeypatch: pytest.MonkeyPatch
) -> None:
    import samcloud.drone.run_environment as run_environment_module

    project = workdir / "p_bench"
    project.mkdir()
    out_dir = workdir / "out"
    published_dxf = workdir / "published.dxf"
    published_dxf.write_text("", encoding="utf-8")
    calls: list[dict] = []

    def _steps(*, qa: str = "done", buildings: str = "done", publish_error=None):
        steps = {
            "buildings": {"status": buildings, "seconds": 2.0},
            "scene": {"status": "done", "seconds": 0.5},
            "ai_review": {
                "status": "done",
                "outputs": {"status": "skipped", "reason": "cad-only export"},
            },
            "export": {
                "status": "done",
                "seconds": 1.5,
                "outputs": {"published": {"dxf": str(published_dxf)}},
            },
            "qa": {"status": qa, "seconds": 0.25},
            "report": {"status": "done", "seconds": 0.1},
        }
        if qa != "done":
            steps["qa"]["error"] = "qa boom"
        if buildings != "done":
            steps["buildings"]["error"] = "buildings boom"
        if publish_error is not None:
            steps["export"]["outputs"]["publish_error"] = publish_error
        return steps

    def fake_run_environment(project_dir, **kwargs):
        calls.append({"project_dir": project_dir, "kwargs": kwargs})
        return {"out_dir": str(out_dir), "steps": _steps()}

    monkeypatch.setattr(run_environment_module, "run_environment", fake_run_environment)
    monkeypatch.delenv("SAMCLOUD_CONFIG_OVERLAY", raising=False)

    result = drone_cad.run_drone_cad(project, cad_only=True)
    assert result["completed"] is True
    assert result["out_dir"] == str(out_dir)
    assert result["failed_steps"] == []
    assert result["incomplete_steps"] == []
    assert result["errors"] == {}
    assert result["published"]["dxf"] == str(published_dxf)
    assert result["config_overlay"] is None
    assert result["steps"]["export"] == {
        "status": "done",
        "seconds": 1.5,
        "error": None,
    }
    # the summary must stay machine readable (measure parses it from stdout)
    assert json.loads(json.dumps(result))["completed"] is True

    kwargs = calls[-1]["kwargs"]
    assert Path(calls[-1]["project_dir"]) == Path(project)
    assert isinstance(kwargs["config"], dict)
    assert kwargs["steps"] == drone_cad.DRONE_STEPS
    assert kwargs["cad_only"] is True
    assert kwargs["ai_review"] is False
    assert kwargs["resume"] is True

    def fake_qa_failed(project_dir, **kwargs):
        return {"out_dir": str(out_dir), "steps": _steps(qa="failed")}

    monkeypatch.setattr(run_environment_module, "run_environment", fake_qa_failed)
    failed = drone_cad.run_drone_cad(project)
    assert failed["completed"] is False
    assert failed["failed_steps"] == ["qa"]
    assert failed["errors"] == {"qa": "qa boom"}
    assert failed["steps"]["qa"]["status"] == "failed"

    # a failed non-terminal step fails the run even when export/qa are done
    def fake_buildings_failed(project_dir, **kwargs):
        return {"out_dir": str(out_dir), "steps": _steps(buildings="failed")}

    monkeypatch.setattr(
        run_environment_module, "run_environment", fake_buildings_failed
    )
    buildings_failed = drone_cad.run_drone_cad(project)
    assert buildings_failed["completed"] is False
    assert buildings_failed["failed_steps"] == ["buildings"]

    # a publish failure / missing published DXF fails the run
    def fake_publish_failed(project_dir, **kwargs):
        return {
            "out_dir": str(out_dir),
            "steps": _steps(publish_error="publish boom"),
        }

    monkeypatch.setattr(run_environment_module, "run_environment", fake_publish_failed)
    publish_failed = drone_cad.run_drone_cad(project)
    assert publish_failed["completed"] is False
    assert publish_failed["publish_error"] == "publish boom"

    # a missing qa step never counts as completed
    def fake_no_qa(project_dir, **kwargs):
        steps = _steps()
        steps.pop("qa")
        return {"out_dir": str(out_dir), "steps": steps}

    monkeypatch.setattr(run_environment_module, "run_environment", fake_no_qa)
    assert drone_cad.run_drone_cad(project)["completed"] is False


def test_load_bench_drone_config_merges_the_overlay(
    workdir, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = workdir / "p_bench"
    project.mkdir()
    overlay_file = workdir / "overlay_drone.yml"
    overlay_file.write_text(yaml.safe_dump(_DRONE_OVERLAY), encoding="utf-8")

    monkeypatch.delenv("SAMCLOUD_CONFIG_OVERLAY", raising=False)
    baseline = drone_cad.load_bench_drone_config(project)
    assert isinstance(baseline, dict) and baseline
    assert "bench_probe_marker" not in baseline["buildings"]["footprint"]

    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(overlay_file))
    overlaid = drone_cad.load_bench_drone_config(project)
    assert overlaid["buildings"]["footprint"]["method"] == "facade_arrangement"
    assert overlaid["buildings"]["footprint"]["bench_probe_marker"] == 42
    # the merge is deep: the rest of the shipped config survives
    assert set(baseline).issubset(set(overlaid))
    assert set(baseline["buildings"]).issubset(set(overlaid["buildings"]))

    # run_drone_cad reports the overlay it ran with
    import samcloud.drone.run_environment as run_environment_module

    monkeypatch.setattr(
        run_environment_module,
        "run_environment",
        lambda project_dir, **kwargs: {"out_dir": "X", "steps": {}},
    )
    summary = drone_cad.run_drone_cad(project)
    assert summary["config_overlay"] == str(overlay_file)
    assert summary["completed"] is False


def test_drone_cad_main_prints_the_sentinel_line(
    workdir, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project = workdir / "p_bench"
    project.mkdir()
    calls: list[dict] = []

    def _payload(completed: bool) -> dict:
        return {
            "completed": completed,
            "steps": {
                "export": {"status": "done", "seconds": 1.0, "error": None},
                "qa": {
                    "status": "done" if completed else "failed",
                    "seconds": 0.5,
                    "error": None if completed else "qa boom",
                },
            },
            "out_dir": str(project),
            "failed_steps": [] if completed else ["qa"],
            "errors": {} if completed else {"qa": "qa boom"},
            "config_overlay": None,
        }

    def _fake(completed: bool):
        payload = _payload(completed)

        def fake(project_arg, **kwargs):
            calls.append({"project": project_arg, "kwargs": kwargs})
            return dict(payload)

        return fake, payload

    fake_ok, payload_ok = _fake(True)
    monkeypatch.setattr(drone_cad, "run_drone_cad", fake_ok)
    assert (
        drone_cad.main(
            [
                "--project",
                str(project),
                "--cad-only",
                "--ai-review",
                "1",
                "--ai-provider",
                "pp",
                "--ai-model",
                "mm",
            ]
        )
        == 0
    )
    lines = capsys.readouterr().out.splitlines()
    assert drone_cad.RESULT_PREFIX == "BENCH_DRONE_CAD_RESULT="
    assert lines[0].startswith("BENCH_DRONE_CAD_RESULT=")
    assert json.loads(lines[0][len(drone_cad.RESULT_PREFIX) :]) == payload_ok
    assert calls[-1]["kwargs"] == {
        "steps": drone_cad.DRONE_STEPS,
        "cad_only": True,
        "ai_review": True,
        "ai_provider": "pp",
        "ai_model": "mm",
        "resume": True,
    }

    fake_bad, payload_bad = _fake(False)
    monkeypatch.setattr(drone_cad, "run_drone_cad", fake_bad)
    assert drone_cad.main(["--project", str(project), "--no-resume"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(drone_cad.RESULT_PREFIX)
    assert json.loads(lines[0][len(drone_cad.RESULT_PREFIX) :]) == payload_bad
    assert calls[-1]["kwargs"] == {
        "steps": drone_cad.DRONE_STEPS,
        "cad_only": False,
        "ai_review": False,
        "ai_provider": None,
        "ai_model": None,
        "resume": False,
    }
