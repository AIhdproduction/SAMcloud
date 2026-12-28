# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Ground outdoors seen through a window or from a balcony is no storey; real storeys, also small or sparse ones, stay."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from samcloud.dxf.levels import detect_levels

WALL, CEILING, FLOOR = 100, 101, 102


def plane(x0: float, y0: float, x1: float, y1: float, z: float, code: int, step: float = 0.1) -> tuple[np.ndarray, int]:
    x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, z))), code


def wall(x0: float, y0: float, x1: float, y1: float, z0: float, z1: float) -> tuple[np.ndarray, int]:
    along = np.linspace(0.0, 1.0, max(2, int(np.hypot(x1 - x0, y1 - y0) / 0.1)))
    t, z = np.meshgrid(along, np.arange(z0, z1, 0.1))
    return np.column_stack((x0 + t.ravel() * (x1 - x0), y0 + t.ravel() * (y1 - y0), z.ravel())), WALL


def box(x0: float, y0: float, x1: float, y1: float, z0: float, z1: float) -> list[tuple[np.ndarray, int]]:
    return [wall(x0, y0, x1, y0, z0, z1), wall(x1, y0, x1, y1, z0, z1), wall(x1, y1, x0, y1, z0, z1), wall(x0, y1, x0, y0, z0, z1)]


def room(x0: float, y0: float, x1: float, y1: float, z: float, height: float = 2.5) -> list[tuple[np.ndarray, int]]:
    return [plane(x0, y0, x1, y1, z, FLOOR), plane(x0, y0, x1, y1, z + height, CEILING), *box(x0, y0, x1, y1, z, z + height)]


def walk(x0: float, y0: float, x1: float, y1: float, z: float, count: int = 12) -> np.ndarray:
    return np.column_stack((np.linspace(x0, x1, count), np.linspace(y0, y1, count), np.full(count, z + 1.6)))


def floors(parts: list[tuple[np.ndarray, int]], cameras: np.ndarray | None) -> list[float]:
    xyz = np.vstack([points for points, _ in parts])
    classes = np.concatenate([np.full(len(points), code, dtype=np.uint8) for points, code in parts])
    return [round(level.floor_z, 1) for level in detect_levels(xyz, classes, cameras=cameras)]


FLAT = room(0, 0, 10, 8, 3.0)
IN_FLAT = walk(1, 1, 9, 7, 3.0)
GARDEN = [plane(2, -9, 8, -4, 0.0, FLOOR)]


@pytest.mark.parametrize("outside", [
    GARDEN,  # seen from the balcony
    [*GARDEN, wall(2, -9, 8, -9, 0.0, 1.8)],  # a fence
    [*GARDEN, wall(2, -9.1, 8, -9.1, 0.0, 6.5)],  # the house across the street
    [*GARDEN, *box(1.9, -9.1, 8.1, -3.9, 0.0, 6.5)],  # a courtyard between facades
    [*GARDEN, plane(2, -4.8, 8, -4, 2.8, CEILING)],  # its edge lies below the balcony
], ids=["garden", "fence", "facade", "courtyard", "balcony"])
def test_ground_seen_from_a_flat_is_no_storey(outside: list[tuple[np.ndarray, int]]) -> None:
    assert floors([*FLAT, *outside], None) == [0.0, 3.0]  # without cameras it cannot be told
    assert floors([*FLAT, *outside], IN_FLAT) == [3.0]


def test_a_slope_above_the_floor_is_no_storey_and_no_ceiling() -> None:
    parts = [*room(0, 0, 10, 8, 0.0, 2.9), plane(2, 9, 8, 14, 2.2, FLOOR)]
    xyz, classes = np.vstack([points for points, _ in parts]), np.concatenate([np.full(len(points), code) for points, code in parts])
    level, = detect_levels(xyz, classes, cameras=walk(1, 1, 9, 7, 0.0))
    assert (level.name, level.id) == ("1", "level_1") and level.floor_z == pytest.approx(0.0, abs=0.06) and level.ceiling_z == pytest.approx(2.9, abs=0.06)


@pytest.mark.parametrize(("parts", "cameras", "expected"), [
    # a small cellar with a ceiling nobody labelled, visited
    ([*FLAT, plane(1, 1, 3, 3, 0.0, FLOOR)], np.vstack((IN_FLAT, walk(1.5, 1.5, 2.5, 2.5, 0.0, 4))), [0.0, 3.0]),
    # a cellar under the flat seen down the stairs only
    ([*FLAT, plane(1, 1, 3, 3, 0.0, FLOOR)], IN_FLAT, [0.0, 3.0]),
    # a room beside the flat seen through a door above some steps, its ceiling not reconstructed
    ([*FLAT, plane(10.2, 0, 14, 4, 0.0, FLOOR), *box(10.2, 0, 14, 4, 0.0, 2.4)], IN_FLAT, [0.0, 3.0]),
    # a storey of few points where somebody walked: no ceiling, no walls
    ([*FLAT, plane(12, 0, 18, 6, 0.0, FLOOR, 0.4)], np.vstack((IN_FLAT, walk(13, 1, 17, 5, 0.0, 5))), [0.0, 3.0]),
    # an attic without a ceiling class
    ([*FLAT, plane(1, 1, 9, 7, 6.0, FLOOR)], np.vstack((IN_FLAT, walk(2, 2, 8, 6, 6.0))), [3.0, 6.0]),
    # a gallery in a high room: the room ceiling lies over it
    ([plane(0, 0, 10, 8, 0.0, FLOOR), plane(0, 0, 10, 8, 5.6, CEILING), plane(0, 0, 3, 8, 3.0, FLOOR)], walk(1, 1, 9, 7, 0.0), [0.0, 3.0]),
    # only ground, walked on: nothing better is there
    (GARDEN, walk(3, -8, 7, -5, 0.0), [0.0]),
], ids=["cellar", "cellar unseen ceiling", "side room", "sparse", "attic", "gallery", "outdoor"])
def test_real_storeys_stay(parts: list[tuple[np.ndarray, int]], cameras: np.ndarray, expected: list[float]) -> None:
    assert floors(parts, None) == expected
    assert floors(parts, cameras) == expected


def test_cameras_in_another_frame_decide_nothing() -> None:
    assert floors([*FLAT, *GARDEN], IN_FLAT + (2_600_000.0, 1_200_000.0, 400.0)) == [0.0, 3.0]
    assert floors([*FLAT, *GARDEN], np.full((5, 3), np.nan)) == [0.0, 3.0]


def test_a_garden_below_a_stairwell_whose_floors_have_other_classes() -> None:
    """The garden is the only floor-class surface: the landings are found from the slabs and it still goes."""
    parts = [plane(0, 0, 6, 6, 2.8, CEILING), plane(0, 0, 6, 6, 3.0, 1), plane(0, 0, 6, 6, 5.5, CEILING), plane(2, -9, 8, -4, 0.0, FLOOR)]
    assert floors(parts, None) == [0.0, 3.0]
    assert floors(parts, walk(1, 1, 5, 5, 3.0)) == [3.0]


# ------------------------------------------------------------------------------------------------ stored storeys and their files


def _levels(*floor_z: float) -> list[dict[str, Any]]:
    return [{"id": f"level_{n}", "name": str(n), "floor_z": z, "ceiling_z": z + 2.5, "checked": True} for n, z in enumerate(floor_z, 1)]


def test_a_storey_keeps_its_id_at_its_place() -> None:
    from samcloud.dxf.storey_files import keep_storey_ids

    before = _levels(0.0, 3.0, 6.0)
    kept = keep_storey_ids(before, _levels(3.01, 6.0))
    assert [(level["id"], level["name"], level["floor_z"]) for level in kept] == [("level_2", "1", 3.0), ("level_3", "2", 6.0)]
    assert keep_storey_ids(kept, _levels(3.01, 6.0)) == kept  # and so it stays at every later detection
    assert keep_storey_ids(kept[:1], _levels(3.0)) == kept[:1]
    assert keep_storey_ids(before, _levels(0.0, 3.0, 6.0)) == before

    def places(found: list[dict[str, Any]], stored: list[dict[str, Any]] = before) -> list[tuple[str, float]]:
        return [(level["id"], level["floor_z"]) for level in keep_storey_ids(stored, found)]

    assert places(_levels(3.3, 6.0)) == [("level_2", 3.3), ("level_3", 6.0)]  # new height: the plan is made again, the edits stay
    assert places(_levels(3.0, 9.0)) == [("level_2", 3.0), ("level_4", 9.0)]  # not the one of the storey that is gone
    assert places(_levels(0.0, 3.0), kept[:1]) == [("level_1", 0.0), ("level_2", 3.0)]
    assert places(_levels(-3.0, 0.0), _levels(0.0)) == [("level_2", -3.0), ("level_1", 0.0)]  # never the id of a kept one
    unchecked = [{**before[0], "checked": False}]
    assert keep_storey_ids(unchecked, _levels(0.0)) == unchecked


def _project(root: Path) -> Path:
    from samcloud.dxf.state import DxfProjectState, cloud_stamp, save_state

    project = root / "flat"
    cloud = project / "products" / "classified" / "classified.ply"
    cloud.parent.mkdir(parents=True)
    cloud.write_bytes(b"ply")
    (project / "reports").mkdir()
    save_state(project, DxfProjectState(levels=_levels(0.0, 3.0), levels_meta={"source": "detected", "cloud": cloud_stamp(cloud), "detector": 3}, frame_origin=[0.0, 0.0, 0.0]))
    products = project / "products"
    for level, name in (("level_1", "1"), ("level_2", "2")):
        for folder in (products / "dxf" / level / "ortho", products / "ortho" / level, products / "bim" / level, products / "assistant" / level,
                       project / "reports" / "ai_dossiers" / level):
            folder.mkdir(parents=True)
            (folder / "own.json").write_text(json.dumps({"level_name": name}), encoding="utf-8")
        for kind in ("ai_review", "ai_quality"):
            (project / "reports" / f"{kind}_{level}.json").write_text("{}", encoding="utf-8")
        export = products / "dxf" / "export"
        export.mkdir(exist_ok=True)
        for part in ("clean", "3d"):
            (export / f"flat_{name}_{part}.dxf").write_text(level, encoding="utf-8")
    (products / "dxf" / "level_10").mkdir()
    (project / "reports" / "ai_review_level_10.json").write_text("{}", encoding="utf-8")
    (export / "last_export.json").write_text(json.dumps({"files": ["C:/x/flat_1_clean.dxf"], "file_languages": {"flat_1_clean.dxf": "de", "flat_Site_clean.dxf": "en"},
                                                         "assistant": [{"level": "level_1"}, {"level": "level_2"}]}), encoding="utf-8")
    (project / "reports" / "ai_review_stamp.json").write_text(json.dumps({"level_1": {}, "level_2": {}}), encoding="utf-8")
    (project / "reports" / "auto_dxf.json").write_text(json.dumps({"status": "completed", "levels": ["level_1", "level_2"], "ai_review_lines": ["one", "two"],
        "ai_review": [{"level": "level_1", "line": "one"}, {"level": "level_2", "line": "two"}]}), encoding="utf-8")
    (project / "reports" / "run_summary.txt").write_text("done\nINFO [AI review] one\nINFO [AI review] two\n", encoding="utf-8")
    return project


def test_a_new_detection_puts_the_files_of_a_dropped_storey_aside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf import jobs
    from samcloud.dxf.cancel import CancelToken
    from samcloud.dxf.state import load_state

    project = _project(tmp_path)
    parts = [*FLAT, *GARDEN]
    cloud = np.vstack([points for points, _ in parts]), np.concatenate([np.full(len(points), code, dtype=np.uint8) for points, code in parts])
    monkeypatch.setattr(jobs, "_load_points_for_analysis", lambda *_args, **_kwargs: cloud)
    monkeypatch.setattr("samcloud.core.scale_estimate.camera_centres", lambda _project: IN_FLAT)
    state = load_state(project)
    state.levels = [{**level, "floor_z": found["floor_z"], "ceiling_z": found["ceiling_z"]} for level, found in zip(state.levels, jobs._detect_state_levels(state, *cloud))]
    jobs.save_state(project, state)
    jobs.run_levels(project, project / "products/classified/classified.ply", lambda *_: None, CancelToken(), logging.getLogger("test"))

    assert [(level["id"], level["name"]) for level in load_state(project).levels] == [("level_2", "1")]
    products, reports = project / "products", project / "reports"
    for kind in ("dxf", "bim", "ortho", "assistant"):
        assert not (products / kind / "level_1").exists() and list((products / kind / "level_2").rglob("own.json"))
    assert list((products / "assistant" / "deleted").glob("level_1_*"))
    assert [path.name for path in (products / "dxf" / "export").iterdir()] == ["last_export.json"]  # both names are used otherwise now
    manifest = json.loads((products / "dxf" / "export" / "last_export.json").read_text(encoding="utf-8"))
    assert manifest == {"files": [], "file_languages": {"flat_Site_clean.dxf": "en"}, "assistant": [{"level": "level_2"}]}
    assert sorted(path.name for path in reports.glob("ai_review_*.json")) == ["ai_review_level_10.json", "ai_review_level_2.json", "ai_review_stamp.json"]
    assert (products / "dxf" / "level_10").is_dir() and not (reports / "ai_dossiers" / "level_1").exists()
    assert json.loads((reports / "ai_review_stamp.json").read_text(encoding="utf-8")) == {"level_2": {}}
    assert json.loads((reports / "auto_dxf.json").read_text(encoding="utf-8"))["levels"] == ["level_2"]
    assert "[AI review] one" not in (reports / "run_summary.txt").read_text(encoding="utf-8")
    aside, = (products / "outdated_storeys").iterdir()
    assert (aside / "products" / "bim" / "level_1" / "own.json").is_file() and (aside / "products" / "dxf" / "export" / "flat_1_clean.dxf").read_text() == "level_1"
    assert json.loads((aside / "records" / "ai_review_stamp.json").read_text(encoding="utf-8")) == {"level_1": {}, "level_2": {}}


@pytest.mark.parametrize("source", ["user", "detected"])
def test_detecting_again_keeps_what_the_user_made_of_the_storeys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    from samcloud.dxf import jobs
    from samcloud.dxf.cancel import CancelToken
    from samcloud.dxf.state import load_state

    project = _project(tmp_path)
    state = load_state(project)
    state.levels_meta["source"] = source
    if source == "user":
        state.levels[0].update(ceiling_z=2.2, checked=False)
        state.levels[1].update(name="Attic")
        (project / "products/dxf/export/flat_Attic_clean.dxf").write_text("mine", encoding="utf-8")
    jobs.save_state(project, state)
    monkeypatch.setattr(jobs, "_load_points_for_analysis", lambda *_args, **_kwargs: (np.zeros((1, 3)), np.zeros(1)))
    monkeypatch.setattr(jobs, "_detect_state_levels", lambda *_args, **_kwargs: _levels(0.0, 3.0))
    for _ in range(2):  # the second click must not replace what the first one kept
        jobs.run_levels(project, project / "products/classified/classified.ply", lambda *_: None, CancelToken(), logging.getLogger("test"))
    folders = list((project / "products" / "outdated_storeys").glob("*"))
    if source == "detected":  # the same storeys again: nothing to keep
        assert folders == []
        return
    folder, = folders
    assert json.loads((folder / "storeys.json").read_text(encoding="utf-8"))["levels"] == state.levels
    assert (folder / "products/dxf/export/flat_Attic_clean.dxf").read_text(encoding="utf-8") == "mine"
    assert (project / "products/dxf/level_2/ortho/own.json").is_file()  # the same floor: its plan stays


def _finished_project(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Both storeys calculated, the upper one with an accepted AI edit; export steps that only leave their files."""
    import hashlib

    from samcloud.dxf import jobs
    from samcloud.dxf.state import load_state, save_state

    project = _project(root)
    products = project / "products"
    parts = [*FLAT, *GARDEN]
    xyz, classes = np.vstack([points for points, _ in parts]), np.concatenate([np.full(len(points), code, dtype=np.uint8) for points, code in parts])
    monkeypatch.setattr("samcloud.core.scale_estimate.camera_centres", lambda _project: IN_FLAT)
    state = load_state(project)
    state.mode_override = "indoor"
    state.levels = [{**level, "floor_z": found["floor_z"], "ceiling_z": found["ceiling_z"]} for level, found in zip(state.levels, jobs._detect_state_levels(state, xyz, classes))]
    save_state(project, state)
    np.savez(products / "dxf" / "preview.npz", xyz=xyz, cls=classes, origin=np.zeros(3), scale_factor=1.0)
    cloud = products / "classified" / "classified.ply"
    (products / "dxf" / "las_info.json").write_text(json.dumps({"las_path": str(cloud.resolve())}), encoding="utf-8")
    cache, assistant = products / "dxf" / "level_2" / "ortho", products / "assistant" / "level_2"
    for path in (cache / "plan_model.json", cache / "result.json", assistant / "plan_model.base.json"):
        path.write_text('{"level_id":"level_2","level_name":"2","walls":[1.10]}', encoding="utf-8")
    digest = hashlib.sha256((cache / "plan_model.json").read_bytes()).hexdigest()
    (assistant / "state.json").write_text(json.dumps({"plan_model_sha256": digest}), encoding="utf-8")
    (project / "reports" / "ai_review_stamp.json").write_text(json.dumps({"level_1": {}, "level_2": {"plan_sha256": digest}}), encoding="utf-8")
    (project / "reports" / "protocol_1.pdf").write_bytes(b"with both storeys")

    def export(folder: Path, _las: Path, level: str, *_args: Any, **_kwargs: Any) -> None:
        name = next(item["name"] for item in load_state(folder).levels if item["id"] == level)
        (folder / "products" / "dxf" / "export" / f"flat_{name}_clean.dxf").write_text(f"new {level}", encoding="utf-8")

    def export_ifc(folder: Path, _las: Path, level: str, *_args: Any, **_kwargs: Any) -> None:
        building = folder / "products" / "bim" / "building"
        building.mkdir(exist_ok=True)
        (building / "building.json").write_text(json.dumps({"levels": [level]}), encoding="utf-8")

    monkeypatch.setattr(jobs, "run_export", export)
    monkeypatch.setattr(jobs, "run_export_ifc", export_ifc)
    monkeypatch.setattr("samcloud.report.generate.generate_protocol", lambda folder: folder / "reports" / "protocol_2.pdf")
    return project


def _content(project: Path) -> dict[str, bytes]:
    return {path.relative_to(project).as_posix(): path.read_bytes() for path in project.rglob("*") if path.is_file() and "outdated_storeys" not in path.parts}


def test_the_command_keeps_the_finished_storey_with_its_edits_and_can_be_undone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    from samcloud.dxf.state import load_state
    from samcloud.dxf.storey_files import drop_storeys, undo

    project = _finished_project(tmp_path, monkeypatch)
    products, before = project / "products", _content(project)
    assert drop_storeys(project, dry_run=True)["status"] == "planned" and _content(project) == before
    result = drop_storeys(project)
    assert result["status"] == "done" and [item["id"] for item in result["dropped"]] == ["level_1"]
    assert [(level["id"], level["name"]) for level in load_state(project).levels] == [("level_2", "1")]
    plan = products / "dxf" / "level_2" / "ortho" / "plan_model.json"
    assert plan.read_text(encoding="utf-8") == '{"level_id":"level_2","level_name":"1","walls":[1.10]}'  # nothing but the name
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()
    assert json.loads((products / "assistant" / "level_2" / "state.json").read_text(encoding="utf-8"))["plan_model_sha256"] == digest
    assert json.loads((project / "reports" / "ai_review_stamp.json").read_text(encoding="utf-8")) == {"level_2": {"plan_sha256": digest}}
    assert sorted(path.name for path in (products / "dxf" / "export").glob("*.dxf")) == ["flat_1_clean.dxf"]
    assert (products / "dxf" / "export" / "flat_1_clean.dxf").read_text(encoding="utf-8") == "new level_2"
    assert not (project / "reports" / "protocol_1.pdf").exists()
    assert drop_storeys(project)["status"] == "nothing to do"
    undo(project, result["backup"])
    assert _content(project) == before


def test_the_command_puts_the_project_back_after_an_error_and_refuses_a_running_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import time

    from samcloud.dxf import jobs
    from samcloud.dxf.state import load_state, mark_levels_edited, save_state
    from samcloud.dxf.storey_files import NotPossible, drop_storeys

    project = _finished_project(tmp_path, monkeypatch)
    before = _content(project)

    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(jobs, "run_export_ifc", broken)
    with pytest.raises(OSError, match="disk full"):
        drop_storeys(project)
    assert _content(project) == before
    progress = project / "reports" / "progress.json"
    progress.write_text(json.dumps({"stage": "DXF/IFC export", "updated_at": time.time()}), encoding="utf-8")
    with pytest.raises(NotPossible, match="being calculated"):
        drop_storeys(project)
    progress.write_text(json.dumps({"stage": "Complete"}), encoding="utf-8")
    os.utime(project / "products/dxf/preview.npz", ns=(0, 0))
    with pytest.raises(NotPossible, match="point cloud changed"):
        drop_storeys(project)
    state = load_state(project)
    mark_levels_edited(state)
    save_state(project, state)
    with pytest.raises(NotPossible, match="by hand"):
        drop_storeys(project)


@pytest.mark.parametrize("floors", [(3.0,), (3.0, 6.0)])
def test_the_next_detection_leaves_the_kept_storeys_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, floors: tuple[float, ...]) -> None:
    from samcloud.dxf import jobs
    from samcloud.dxf.cancel import CancelToken
    from samcloud.dxf.state import load_state

    project = _project(tmp_path)
    state = load_state(project)
    state.levels = [{**level, "id": f"level_{number}"} for number, level in enumerate(_levels(*floors), 2)]  # level_1 was dropped before
    jobs.save_state(project, state)
    monkeypatch.setattr(jobs, "_load_points_for_analysis", lambda *_args, **_kwargs: (np.zeros((1, 3)), np.zeros(1)))
    monkeypatch.setattr(jobs, "_detect_state_levels", lambda *_args, **_kwargs: _levels(*floors))
    before = {name: data for name, data in _content(project).items() if name != "products/dxf/state.json"}
    jobs.run_levels(project, project / "products/classified/classified.ply", lambda *_: None, CancelToken(), logging.getLogger("test"))
    assert load_state(project).levels == state.levels
    assert {name: data for name, data in _content(project).items() if name != "products/dxf/state.json"} == before
    assert not (project / "products" / "outdated_storeys").exists()


windows = pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to move open files")


@windows
@pytest.mark.parametrize("name", ["reports/protocol_1.pdf", "products/ortho/level_1/own.json", "products/ortho/level_2/own.json", "products/dxf/export/flat_2_clean.dxf",
                                  "products/dxf/state.json"])
def test_the_command_refuses_open_files_and_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    from samcloud.dxf.storey_files import NotPossible, drop_storeys

    project = _finished_project(tmp_path, monkeypatch)
    before = _content(project)
    with open(project / name, "rb"), pytest.raises(NotPossible) as refused:
        drop_storeys(project)
    assert name in str(refused.value) and _content(project) == before and not (project / "products" / "outdated_storeys").exists()
    assert drop_storeys(project)["status"] == "done"


@windows
def test_putting_back_goes_on_beside_an_open_file_and_names_the_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from samcloud.dxf import jobs
    from samcloud.dxf.storey_files import drop_storeys, main

    project, opened = _finished_project(tmp_path, monkeypatch), []
    before, export_ifc = _content(project), jobs.run_export_ifc

    def opens_and_fails(*args: Any, **kwargs: Any) -> None:
        export_ifc(*args, **kwargs)
        opened.append(open(project / "products/bim/building/building.json", "rb"))  # the new model, while the command runs
        opened.append(open(project / "products/ortho/level_2/own.json", "rb"))
        raise OSError("disk full")

    monkeypatch.setattr(jobs, "run_export_ifc", opens_and_fails)
    assert main(["--project", str(project)]) == 1
    told = json.loads(capsys.readouterr().out)
    backup, = (project / "products" / "outdated_storeys").iterdir()
    assert str(backup) in told["reason"] and "building.json" in told["reason"] and "own.json" not in told["reason"]
    now = _content(project)
    assert {name for name in {*before, *now} if before.get(name) != now.get(name)} == {"products/bim/building/building.json"}  # all others are back
    for file in opened:
        file.close()
    monkeypatch.setattr(jobs, "run_export_ifc", export_ifc)
    result = drop_storeys(project)  # puts the last file back first
    assert result["status"] == "done" and result["repaired"] == [str(backup)]
    assert main(["--project", str(project), "--undo", result["backup"]]) == 0 and _content(project) == before


@windows
@pytest.mark.parametrize("name", ["products/bim/level_1/own.json", "products/dxf/export/flat_1_clean.dxf"])
def test_a_new_detection_refuses_open_files_and_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    from samcloud.dxf import jobs
    from samcloud.dxf.cancel import CancelToken
    from samcloud.dxf.state import load_state
    from samcloud.dxf.storey_files import FilesInUse

    project = _project(tmp_path)
    monkeypatch.setattr(jobs, "_load_points_for_analysis", lambda *_args, **_kwargs: (np.zeros((1, 3)), np.zeros(1)))
    monkeypatch.setattr(jobs, "_detect_state_levels", lambda *_args, **_kwargs: _levels(3.0))
    before = _content(project)

    def detect() -> None:
        jobs.run_levels(project, project / "products/classified/classified.ply", lambda *_: None, CancelToken(), logging.getLogger("test"))

    with open(project / name, "rb"), pytest.raises(FilesInUse, match=Path(name).name):
        detect()
    assert _content(project) == before
    detect()
    assert [level["id"] for level in load_state(project).levels] == ["level_2"] and not (project / name).exists()


class _Killed(BaseException):
    """Ends the process: nothing after it runs, no putting back either."""


@pytest.mark.parametrize("step", ["save_storeys", "run_export", "run_export_ifc"])
@pytest.mark.parametrize("by", ["command", "job"])
def test_a_command_that_was_killed_is_put_in_order_by_the_next_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str, by: str) -> None:
    from samcloud.dxf import jobs, storey_files

    project = _finished_project(tmp_path, monkeypatch)
    before = _content(project)

    def killed(*_args: Any, **_kwargs: Any) -> None:
        raise _Killed

    with monkeypatch.context() as patched:
        patched.setattr("samcloud.assistant.storeys.save_storeys" if step == "save_storeys" else f"samcloud.dxf.jobs.{step}", killed)
        patched.setattr(storey_files, "undo", lambda *_args, **_kwargs: None)
        with pytest.raises(_Killed):
            storey_files.drop_storeys(project)
    half = _content(project)
    assert half != before and storey_files.drop_storeys(project, dry_run=True)["status"] == "unfinished" and _content(project) == half
    if by == "command":
        result = storey_files.drop_storeys(project)
        assert result["status"] == "done" and len(result["repaired"]) == 1
        assert storey_files.drop_storeys(project)["status"] == "nothing to do"
        storey_files.undo(project, result["backup"])
        assert _content(project) == before
        return
    seen = []
    monkeypatch.setattr(jobs, "run_align", lambda *_args, **_kwargs: seen.append(_content(project)))
    monkeypatch.setattr("samcloud.engine.scene_zones.refresh_zones", lambda _project: False)
    monkeypatch.setattr("sys.argv", ["jobs", "align", "--project", str(project), "--las", str(project / "products/classified/classified.ply")])
    jobs.main()
    own = {"products/dxf/job.log", "products/dxf/job_status.json"}
    assert {name: data for name, data in seen[0].items() if name not in own} == before


def test_a_command_at_work_is_left_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf import storey_files

    project = _finished_project(tmp_path, monkeypatch)
    folder = project / "products" / "outdated_storeys" / "1"
    folder.mkdir(parents=True)
    (folder / "journal.json").write_text(json.dumps({**storey_files._started(), "copied": [], "pid": os.getppid()}), encoding="utf-8")
    monkeypatch.setattr("samcloud.dxf.job_runner.is_process_alive", lambda _pid: True)
    before = _content(project)
    for call in (storey_files.drop_storeys, storey_files.repair_storeys):
        with pytest.raises(storey_files.NotPossible, match="another process"):
            call(project)
    assert _content(project) == before


@pytest.mark.parametrize("stop", ["before the state", "after the state"])
def test_a_detection_that_was_killed_is_put_in_order_by_the_next_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str) -> None:
    from samcloud.dxf import jobs, storey_files
    from samcloud.dxf.cancel import CancelToken

    project = _project(tmp_path)
    monkeypatch.setattr(jobs, "_load_points_for_analysis", lambda *_args, **_kwargs: (np.zeros((1, 3)), np.zeros(1)))
    monkeypatch.setattr(jobs, "_detect_state_levels", lambda *_args, **_kwargs: _levels(3.0))
    before = _content(project)

    def killed(*_args: Any, **_kwargs: Any) -> None:
        raise _Killed

    with monkeypatch.context() as patched:
        patched.setattr("samcloud.assistant.storeys.save_storeys" if stop == "before the state" else "samcloud.dxf.storey_files.set_storeys_aside", killed)
        with pytest.raises(_Killed):
            jobs.run_levels(project, project / "products/classified/classified.ply", lambda *_: None, CancelToken(), logging.getLogger("test"))
    folder, = storey_files.repair_storeys(project)
    assert storey_files.repair_storeys(project) == []
    if stop == "before the state":
        assert _content(project) == before
        return
    assert not (project / "products/dxf/level_1").exists() and (Path(folder) / "products/dxf/level_1/ortho/own.json").is_file()
    assert (project / "products/dxf/level_2/ortho/own.json").is_file()


def test_the_photo_agreement_of_a_storey_goes_with_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf.storey_files import drop_storeys, undo

    project = _finished_project(tmp_path, monkeypatch)
    for level in ("level_1", "level_2", "level_10"):
        (project / "reports" / f"photo_agreement_{level}.json").write_text(json.dumps({"scope": level}), encoding="utf-8")
    before = _content(project)
    backup = Path(drop_storeys(project)["backup"])
    assert sorted(path.name for path in (project / "reports").glob("photo_*")) == ["photo_agreement_level_10.json", "photo_agreement_level_2.json"]
    assert (backup / "reports" / "photo_agreement_level_1.json").is_file() and (backup / "before/reports/photo_agreement_level_2.json").is_file()
    undo(project, backup)
    assert _content(project) == before
