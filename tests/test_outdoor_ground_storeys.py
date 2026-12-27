# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Ground outdoors seen through a window or from a balcony is no storey; real storeys, also small or sparse ones, stay."""

from __future__ import annotations

import json
import logging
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


def test_a_storey_keeps_its_id_when_one_below_it_is_dropped() -> None:
    from samcloud.dxf.storey_files import keep_storey_ids

    before = _levels(0.0, 3.0, 6.0)
    kept = keep_storey_ids(before, _levels(3.01, 6.0))
    assert [(level["id"], level["name"], level["floor_z"]) for level in kept] == [("level_2", "1", 3.0), ("level_3", "2", 6.0)]
    assert keep_storey_ids(before, _levels(0.0, 3.0, 6.0)) is None  # nothing dropped
    assert keep_storey_ids(before, _levels(3.3, 6.0)) is None  # another height: the plan has to be made again
    assert keep_storey_ids(before, _levels(3.0, 9.0)) is None  # a new one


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
