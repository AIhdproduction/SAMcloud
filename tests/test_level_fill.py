# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Holes of the floor and ceiling levels are closed from the depth evidence, and only there."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.engine import level_fill as lf
from samcloud.engine.profiles.cloud_io import read_cloud, read_npz, write_cloud

WALL, CEILING, FLOOR, WINDOW, STAIRS, FURNITURE = 2, 3, 4, 6, 7, 17
DTYPE = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("scalar_class", "u1"),
         ("fine_term", "u1"), ("instance_id", "u4")]
CEILING_Z = 2.5


def _sheet(x0, x1, y0, y1, z, step=0.0125) -> np.ndarray:
    x, y = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, z)))


def _upright(x0, y0, x1, y1, z0=0.0, z1=CEILING_Z) -> np.ndarray:
    along = np.linspace(0, 1, int(np.hypot(x1 - x0, y1 - y0) / 0.025) + 1)
    a, z = np.meshgrid(along, np.arange(z0, z1, 0.05))
    return np.column_stack((x0 + a.ravel() * (x1 - x0), y0 + a.ravel() * (y1 - y0), z.ravel()))


def _box(points, x0, x1, y0, y1) -> np.ndarray:
    return (points[:, 0] > x0) & (points[:, 0] < x1) & (points[:, 1] > y0) & (points[:, 1] < y1)


HOLES = {"glossy": (1.0, 3.0, 1.0, 3.0), "eye": (4.0, 5.5, 1.0, 3.0), "table": (6.2, 7.2, 1.0, 2.0),
         "podium": (6.0, 7.5, 2.5, 3.5)}


def _scene() -> dict:
    """Room 8 x 4 m. Floor holes: a glossy one with evidence, a stair eye (stray evidence, rays pass), one below a
    table without evidence, a podium 15 cm higher. A balcony behind a glass front (y > 4) at floor height, terrain
    3 m lower. The ceiling has a hole with evidence."""
    rng = np.random.default_rng(4)
    floor = _sheet(0, 8, 0, 4, 0.0)
    for box in HOLES.values():
        floor = floor[~_box(floor, *box)]
    ceiling = _sheet(0, 8, 0, 4, CEILING_Z)
    ceiling = ceiling[~_box(ceiling, 2, 4, 1, 3)]
    terrain = _sheet(0, 4, 5, 6, -3.0)
    parts = [(floor, FLOOR), (ceiling, CEILING), (terrain, FLOOR), (_sheet(6.0, 7.5, 2.5, 3.5, 0.15), FURNITURE),
             (_upright(0, 0, 8, 0), WALL), (_upright(0, 0, 0, 4), WALL), (_upright(8, 0, 8, 4), WALL),
             (_upright(0, 4, 8, 4), WINDOW)]
    xyz = np.vstack([part for part, _ in parts])
    labels = np.concatenate([np.full(len(part), label) for part, label in parts])
    seen = _sheet(0, 8, 0, 4, 0.0, 0.015)
    seen = seen[~_box(seen, *HOLES["eye"]) & ~_box(seen, *HOLES["table"]) & ~_box(seen, *HOLES["podium"])]
    stray = _sheet(*HOLES["eye"], 0.0, 0.02)
    evidence = [(seen, FLOOR), (stray, FLOOR), (_sheet(*HOLES["podium"], 0.15, 0.015), FLOOR),
                (_sheet(0, 8, 4.0, 6, 0.0, 0.015), FLOOR), (_sheet(0, 8, 4.2, 9, -3.0, 0.015), FLOOR),
                (_sheet(0, 8, 0, 4, CEILING_Z, 0.015), CEILING)]
    points = np.vstack([part for part, _ in evidence])
    points[:, 2] += rng.normal(0, 0.01, len(points))
    cells = np.floor(_sheet(0, 8, 0, 4, 0.0, 0.05) / 0.05).astype(int)
    eye = _box((cells + 0.5) * 0.05, *HOLES["eye"])
    free = {"centres": np.vstack([(cells + [0.5, 0.5, layer + 0.5]) * 0.05 for layer in (0, -4)]),
            "through": np.concatenate((np.zeros(len(cells)), np.where(eye, 60, 0))),
            "ending": np.concatenate((np.where(eye, 1, 20), np.zeros(len(cells))))}
    cameras = np.array([[x, 2.0, 1.6] for x in np.arange(0.5, 8, 0.5)] + [[3.0, 3.5, 0.15]])
    return {"xyz": xyz, "labels": labels, "free": free, "cameras": cameras,
            "evidence": {"xyz": points, "class_id": np.concatenate([np.full(len(p), c) for p, c in evidence]),
                         "n_views": np.full(len(points), 5)},
            "levels": [("floor", FLOOR, 0.0), ("floor", FLOOR, -3.0), ("ceiling", CEILING, CEILING_Z)]}


@pytest.fixture(scope="module")
def scene() -> dict:
    return _scene()


def _fill(scene, **changes):
    data = {**scene, **changes}
    return lf.missing_level_points(data["xyz"], data["labels"], data["evidence"], data["free"], data["levels"],
                                   data["cameras"], [WALL, WINDOW], lf.parse_settings(changes.get("settings")))


@pytest.fixture(scope="module")
def filled(scene):
    return _fill(scene)


def _share(points, box, cell=0.05) -> float:
    inside = points[_box(points, *box)]
    cells = np.unique(np.floor(inside[:, :2] / cell).astype(int), axis=0)
    return len(cells) * cell * cell / ((box[1] - box[0]) * (box[3] - box[2]))


def test_seen_holes_are_closed_in_the_usual_density_on_the_level(filled) -> None:
    added, records = filled
    floor, ceiling = (added["xyz"][added["labels"] == label] for label in (FLOOR, CEILING))
    assert _share(floor, HOLES["glossy"]) > 0.98 and _share(ceiling, (2, 4, 1, 3)) > 0.98
    assert set(np.unique(floor[:, 2])) == {0.0} and set(np.unique(ceiling[:, 2])) == {CEILING_Z}  # one thin layer
    per_m2 = _box(floor, *HOLES["glossy"]).sum() / 4.0
    assert per_m2 == pytest.approx(1 / 0.0125 ** 2, rel=0.05)
    assert records[2]["covered_after"] > 0.99 > 0.9 > records[2]["covered_before"]


@pytest.mark.parametrize("hole", ["eye", "table", "podium"])
def test_openings_unseen_places_and_other_surfaces_stay_open(filled, hole) -> None:
    floor = filled[0]["xyz"][filled[0]["labels"] == FLOOR]
    x0, x1, y0, y1 = HOLES[hole]
    assert _box(floor, x0 + 0.1, x1 - 0.1, y0 + 0.1, y1 - 0.1).sum() == 0


def test_the_eye_is_only_held_open_by_the_rays_that_pass(scene) -> None:
    floor = _fill(scene, free=None)[0]
    assert _share(floor["xyz"][floor["labels"] == FLOOR], HOLES["eye"]) > 0.9  # the stray evidence alone would fill it


def test_nothing_is_added_outside_behind_the_glass(scene, filled) -> None:
    assert filled[0]["xyz"][:, 1].max() < 4.15
    assert filled[0]["xyz"][:, 2].min() >= 0.0  # the terrain seen from the room, also by the camera close to the floor
    open_front = scene["labels"] != WINDOW
    added = _fill(scene, xyz=scene["xyz"][open_front], labels=scene["labels"][open_front])[0]["xyz"]
    assert added[:, 1].max() < 4.35  # glass nobody recognised or an open gate: no ceiling was measured above the terrace
    roofed = {name: np.concatenate((values, extra)) for (name, values), extra in zip(
        scene["evidence"].items(), (_sheet(0, 8, 4, 6, CEILING_Z, 0.015), np.full(533 * 133, CEILING), np.full(533 * 133, 5)))}
    added = _fill(scene, xyz=scene["xyz"][open_front], labels=scene["labels"][open_front], evidence=roofed)[0]["xyz"]
    assert added[:, 1].max() > 5.0  # below a roof it is one floor: the ceiling alone made the difference


def test_a_hole_in_floor_and_ceiling_at_the_same_place_is_still_closed(scene) -> None:
    bare = (scene["labels"] == CEILING) & _box(scene["xyz"], *HOLES["glossy"])
    added = _fill(scene, xyz=scene["xyz"][~bare], labels=scene["labels"][~bare])[0]
    assert _share(added["xyz"][added["labels"] == FLOOR], HOLES["glossy"]) > 0.98


def test_existing_surface_gets_no_second_layer(scene) -> None:
    moved = scene["xyz"].copy()
    rows = (scene["labels"] == FLOOR) & _box(moved, 0, 1, 0, 4) & (moved[:, 2] == 0)
    moved[rows, 2] = 0.08  # the same class 8 cm higher: this surface is there
    added = _fill(scene, xyz=moved)[0]["xyz"]
    assert _box(added[added[:, 2] == 0], 0.1, 0.9, 0.1, 3.9).sum() == 0
    landing = scene["labels"].copy()
    landing[rows] = STAIRS  # another class already lies on the level
    added = _fill(scene, labels=landing)[0]["xyz"]
    assert _box(added[added[:, 2] == 0], 0.1, 0.9, 0.1, 3.9).sum() == 0


def test_a_surface_the_cloud_has_nothing_of_is_no_hole_also_in_the_second_run(scene) -> None:
    """A room behind a thin wall whose floor is only evidence: seen by its own camera, but not a hole of the level."""
    small = _upright(8, 0, 9, 0), _upright(8, 4, 9, 4), _upright(9, 0, 9, 4)
    xyz = np.vstack((scene["xyz"], *small))
    labels = np.concatenate((scene["labels"], np.full(sum(map(len, small)), WALL)))
    extra = _sheet(8, 9, 0, 4, 0.0, 0.015)
    evidence = {"xyz": np.vstack((scene["evidence"]["xyz"], extra)),
                "class_id": np.concatenate((scene["evidence"]["class_id"], np.full(len(extra), FLOOR))),
                "n_views": np.full(len(scene["evidence"]["xyz"]) + len(extra), 5)}
    cameras = np.vstack((scene["cameras"], [8.5, 2.0, 1.6]))
    for _ in range(3):
        added = _fill(scene, xyz=xyz, labels=labels, evidence=evidence, cameras=cameras)[0]
        assert not _box(added["xyz"], 8.15, 9, 0, 4).any()
        xyz, labels = np.vstack((xyz, added["xyz"])), np.concatenate((labels, added["labels"]))
    assert not len(added["xyz"])


def test_levels_without_surface_or_with_foreign_evidence_are_left_alone(scene) -> None:
    added, records = _fill(scene, levels=[("floor", FLOOR, 0.12), *scene["levels"]])
    assert "no such level" in records[0]["skipped"] and not np.isclose(added["xyz"][:, 2], 0.12).any()
    shifted = {**scene["evidence"], "xyz": scene["evidence"]["xyz"] + [0, 0, 0.4]}
    added, records = _fill(scene, evidence=shifted)
    assert not len(added["xyz"]) and all("does not lie" in record["skipped"] for record in records)


def test_single_view_evidence_is_not_enough(scene) -> None:
    single = {**scene["evidence"], "n_views": np.ones(len(scene["evidence"]["xyz"]), int)}
    assert not len(_fill(scene, evidence=single)[0]["xyz"])


def _project(root: Path, scene: dict, unit: float = 1.0, packed: bool = True) -> Path:
    classified, depth, reports = root / "products" / "classified", root / "products" / "depth", root / "reports"
    for folder in (classified, depth, reports, root / "products" / "dense" / "sparse"):
        folder.mkdir(parents=True)
    cloud = np.zeros(len(scene["xyz"]), dtype=DTYPE)
    for axis, name in enumerate("xyz"):
        cloud[name] = scene["xyz"][:, axis] * unit
    cloud["scalar_class"], cloud["red"], cloud["green"], cloud["blue"] = scene["labels"], 90, 60, 30
    cloud["fine_term"][scene["labels"] == FLOOR] = 3
    cloud["instance_id"][scene["labels"] == FURNITURE] = 1
    write_cloud(classified / "classified.ply", cloud)
    scores = {"top1_class": scene["labels"].astype(np.uint8), "top1_conf": np.full(len(cloud), 0.9, np.float16),
              "view_count": np.full(len(cloud), 7, np.uint16), "prior_only": np.zeros(len(cloud), bool),
              "fine_labels": np.array(["a", "b"])}
    lf._write_scores(classified / ("classified_scores.npz.gz" if packed else "classified_scores.npz"), scores, packed)
    np.savez(depth / "depth_points.npz", xyz=(scene["evidence"]["xyz"] * unit).astype(np.float32),
             class_id=scene["evidence"]["class_id"].astype(np.uint8), n_views=scene["evidence"]["n_views"].astype(np.uint16))
    np.savez(depth / "free_space.npz", origin=np.zeros(3, np.float32), voxel_m=np.float32(0.05 * unit),
             indices=np.round(scene["free"]["centres"] / 0.05 - 0.5).astype(np.int32),
             through=scene["free"]["through"].astype(np.uint16), ending=scene["free"]["ending"].astype(np.uint16))
    planes = {"floor": {"levels": [0.0, -3.0 * unit]}, "ceiling": {"levels": [CEILING_Z * unit]}}
    (root / "products" / "dense" / "surface_fusion.json").write_text(json.dumps({"planes": planes}), encoding="utf-8")
    (reports / "run_metrics.json").write_text(json.dumps({
        "classified_points": len(cloud), "unknown_points": 100, "settings": {"units_per_metre": {"units_per_metre": unit}}}),
        encoding="utf-8")
    return root


@pytest.fixture
def cameras(scene, monkeypatch):
    def use(unit: float = 1.0) -> None:
        views = [SimpleNamespace(center=camera * unit) for camera in scene["cameras"]]
        monkeypatch.setattr("samcloud.colmap.plane_fill.load_views", lambda _path: views)
    use()
    return use


def _files(root: Path) -> dict[str, tuple[bytes, int]]:
    return {str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file()}


def test_finished_project_is_filled_once_and_keeps_its_old_cloud(tmp_path, scene, cameras) -> None:
    project = _project(tmp_path / "p", scene)
    classified = project / "products" / "classified"
    before, old_bytes = read_cloud(classified / "classified.ply"), (classified / "classified.ply").read_bytes()
    assert lf.main(["--project", str(project)]) == 0
    after, scores = read_cloud(classified / "classified.ply"), read_npz(classified / "classified_scores.npz.gz")
    size = len(after) - len(before)
    assert size > 0 and after[:len(before)].tobytes() == before.tobytes()  # walls, furniture, every old point: as it was
    new = after[len(before):]
    assert set(np.unique(new["scalar_class"])) == {CEILING, FLOOR} and not new["instance_id"].any()
    assert (new["red"] == 90).all() and (new["fine_term"][new["scalar_class"] == FLOOR] == 3).all()
    assert all(len(values) == len(after) for name, values in scores.items() if name != "fine_labels")
    assert np.array_equal(scores["top1_class"], after["scalar_class"]) and scores["prior_only"][-size:].all()
    backup = classified / lf.BACKUP_DIR
    assert (backup / "classified.ply").read_bytes() == old_bytes and (backup / "classified_scores.npz.gz").is_file()
    metrics = json.loads((project / "reports" / "run_metrics.json").read_text(encoding="utf-8"))
    assert metrics["classified_points"] == len(after) and metrics["settings"]["level_fill"]["added_points"] == size
    section = metrics["settings"]["level_fill"]
    assert section["points"] == len(before) and section["final_points"] == len(after)
    first = _files(project)
    assert not [name for name in first if ".level_" in name or lf.SWAP_NAME in name]
    assert lf.main(["--project", str(project)]) == 0
    assert _files(project) == first  # the second run changes no file


def test_a_model_with_other_units_gives_the_same_points(tmp_path, scene, cameras, filled) -> None:
    cameras(2.5)
    project = _project(tmp_path / "p", scene, unit=2.5, packed=False)
    report = lf.fill_project(project, lf.parse_settings(None), out_dir=tmp_path / "out", log=None)
    assert report["added_points"] == pytest.approx(len(filled[0]["labels"]), rel=0.02)
    assert np.abs(read_cloud(tmp_path / "out" / "classified.ply")["z"][-10:] / 2.5).max() <= CEILING_Z + 1e-6


def test_audit_errors_and_old_results_leave_the_project_alone(tmp_path, scene, cameras, monkeypatch) -> None:
    project = _project(tmp_path / "p", scene)
    before = _files(project)
    report = lf.fill_project(project, lf.parse_settings(None), mode="audit", log=None)
    assert report["would_add_points"] > 0 and _files(project) == before

    def broken(*_args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(lf, "_write_scores", broken)
        with pytest.raises(OSError):
            lf.fill_project(project, lf.parse_settings(None), log=None)
    assert _files(project) == before  # no half written cloud, no temporary file
    marker = project / "products" / "depth" / "outdated.txt"
    marker.write_text("old", encoding="utf-8")
    with pytest.raises(lf.LevelFillError, match="older alignment"):
        lf.fill_project(project, lf.parse_settings(None), log=None)
    marker.unlink()
    lf._write_scores(project / "products" / "classified" / "classified_scores.npz.gz", {"top1_class": np.zeros(3)}, True)
    with pytest.raises(lf.LevelFillError, match="row aligned"):
        lf.fill_project(project, lf.parse_settings(None), log=None)


def _content(root: Path) -> dict[str, bytes]:
    return {name: data for name, (data, _) in _files(root).items()}


def _consistent(project: Path) -> int:
    classified = project / "products" / "classified"
    cloud, scores = read_cloud(classified / "classified.ply"), read_npz(classified / "classified_scores.npz.gz")
    assert len(scores["top1_class"]) == len(cloud) and np.array_equal(scores["top1_class"], cloud["scalar_class"])
    assert not [name for name in _files(project) if ".level_" in name or lf.SWAP_NAME in name]
    return len(cloud)


def _break_replace(patch, name: str, error: BaseException, times: int = 1) -> None:
    """``os.replace`` fails when it brings the new version of ``name``."""
    real, left = lf.os.replace, [times]

    def replace(source, target):
        if Path(target).name == name and left[0]:
            left[0] -= 1
            raise error
        return real(source, target)

    patch.setattr(lf.os, "replace", replace)


@pytest.mark.parametrize("name", ["classified.ply", "classified_scores.npz.gz", lf.REPORT_NAME])
@pytest.mark.parametrize("error", [PermissionError("open in the viewer"), KeyboardInterrupt()])
def test_a_failed_exchange_puts_every_file_back(tmp_path, scene, cameras, monkeypatch, name, error) -> None:
    project = _project(tmp_path / "p", scene)
    before = _content(project)
    with monkeypatch.context() as patch:
        _break_replace(patch, name, error)
        with pytest.raises((lf.LevelFillError, KeyboardInterrupt)) as caught:
            lf.fill_project(project, lf.parse_settings(None), log=None)
    if isinstance(error, Exception):
        assert "both are as before" in str(caught.value)
    assert _content(project) == before  # nothing half, no temporary file, no backup of nothing
    assert lf.fill_project(project, lf.parse_settings(None), log=None)["added_points"] > 0
    assert _consistent(project) > len(scene["labels"])


CRASH = """
import os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from samcloud.colmap import plane_fill
from samcloud.engine import level_fill as lf
project, name = Path(sys.argv[1]), sys.argv[2]
views = [SimpleNamespace(center=row) for row in np.load(project / "cameras.npy")]
plane_fill.load_views = lambda _path: views
real = os.replace
def replace(source, target):
    real(source, target)
    if Path(target).name == name:
        os._exit(9)  # the machine goes down right after this file
os.replace = replace
lf.fill_project(project, lf.parse_settings(None), log=None)
"""


@pytest.mark.parametrize("name, completed", [("classified.ply", False), ("classified_scores.npz.gz", False),
                                             (lf.REPORT_NAME, True), (lf.SWAP_NAME, False)])
def test_the_next_start_repairs_a_crash_in_the_middle(tmp_path, scene, cameras, name, completed) -> None:
    import subprocess
    import sys

    project = _project(tmp_path / "p", scene)
    np.save(project / "cameras.npy", scene["cameras"])
    old = (project / "products" / "classified" / "classified.ply").read_bytes()
    result = subprocess.run([sys.executable, "-c", CRASH, str(project), name], cwd=Path(lf.__file__).parents[2])
    assert result.returncode == 9
    folder = project / "products" / "classified"
    assert (folder / lf.SWAP_NAME).is_file()
    with pytest.raises(lf.LevelFillError, match="without --mode audit"):  # audit writes nothing, it says what is wrong
        lf.fill_project(project, lf.parse_settings(None), mode="audit", log=None)
    messages: list[str] = []
    report = lf.fill_project(project, lf.parse_settings(None), log=messages.append)
    assert (report["added_points"] == 0) is completed and any("restored" in text for text in messages) is not completed
    points = _consistent(project)
    metrics = json.loads((project / "reports" / "run_metrics.json").read_text(encoding="utf-8"))
    assert metrics["classified_points"] == points == metrics["settings"]["level_fill"]["final_points"]
    assert (folder / lf.BACKUP_DIR / "classified.ply").read_bytes() == old
    assert not (folder / f"{lf.BACKUP_DIR}_2").exists()


def test_a_cloud_written_after_the_crash_is_never_rolled_back(tmp_path, scene, cameras) -> None:
    project = _project(tmp_path / "p", scene)
    folder = project / "products" / "classified"
    old = folder / ".classified.level_999999999_x.ply"
    old.write_bytes(b"cloud of an older run")
    record = {"pid": 999999999, "started": 0.0, "backup": lf.BACKUP_DIR, "files": [
        {"target": "classified.ply", "new": "gone.ply", "old": old.name, "keep": True, "before": [21, 1], "after": [22, 2]}]}
    (folder / lf.SWAP_NAME).write_text(json.dumps(record), encoding="utf-8")
    cloud = (folder / "classified.ply").read_bytes()
    assert lf.fill_project(project, lf.parse_settings(None), log=None)["added_points"] > 0
    _consistent(project)
    assert (folder / lf.BACKUP_DIR / "classified.ply").read_bytes() == cloud


def test_old_files_that_cannot_be_put_back_are_named_and_restored_later(tmp_path, scene, cameras, monkeypatch) -> None:
    project = _project(tmp_path / "p", scene)
    real, calls = lf.os.replace, []

    def replace(source, target):
        calls.append(Path(target).name)
        if Path(target).name == "classified_scores.npz.gz" or calls.count("classified.ply") > 1:
            raise PermissionError("locked")
        return real(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(lf.os, "replace", replace)
        with pytest.raises(lf.LevelFillError, match="do not match until the next start"):
            lf.fill_project(project, lf.parse_settings(None), log=None)
    assert lf.fill_project(project, lf.parse_settings(None), log=None)["added_points"] > 0
    _consistent(project)


def test_counters_that_could_not_be_written_are_caught_up(tmp_path, scene, cameras, monkeypatch) -> None:
    project = _project(tmp_path / "p", scene)
    path = project / "reports" / "run_metrics.json"
    with monkeypatch.context() as patch:
        _break_replace(patch, "run_metrics.json", PermissionError("locked"))
        with pytest.raises(lf.LevelFillError, match="same command again"):
            lf.fill_project(project, lf.parse_settings(None), log=None)
    points = _consistent(project)
    assert json.loads(path.read_text(encoding="utf-8"))["classified_points"] == len(scene["labels"])
    assert lf.fill_project(project, lf.parse_settings(None), log=None)["added_points"] == 0
    data = json.loads(path.read_text(encoding="utf-8"))
    section = data["settings"]["level_fill"]
    assert data["classified_points"] == points == section["final_points"]
    assert section["points"] == len(scene["labels"]) and section["added_points"] == points - len(scene["labels"])
    assert data["classified_coverage_percent"] == pytest.approx((points - 100) / points * 100)
    files = _files(project)
    lf.fill_project(project, lf.parse_settings(None), log=None)
    assert _files(project) == files


@pytest.mark.parametrize("damage", ["missing", "cut", "empty", "arrays"])
def test_without_free_space_nothing_is_filled_and_the_run_says_so(tmp_path, scene, cameras, damage) -> None:
    project = _project(tmp_path / "p", scene)
    path = project / "products" / "depth" / "free_space.npz"
    if damage == "missing":
        path = path.rename(path.with_suffix(".away"))
    elif damage == "cut":
        path.write_bytes(path.read_bytes()[:500])
    elif damage == "empty":
        np.savez(path, origin=np.zeros(3), voxel_m=0.05, indices=np.empty((0, 3), int), through=[], ending=[])
    else:
        np.savez(path, origin=np.zeros(3), voxel_m=0.05)
    before = _files(project)
    with pytest.raises(SystemExit, match="free_space.npz.*stair eye.*nothing was filled"):
        lf.main(["--project", str(project)])
    assert _files(project) == before


def test_settings_are_checked_and_the_shipped_section_is_on() -> None:
    assert lf.load_settings() == lf.parse_settings(None)
    for wrong in ({"cell": 1}, {"enabled": 1}, {"mode": "off"}, {"support_m": -1}, {"blockers": "wall"}, {"cell_m": 0}):
        with pytest.raises(lf.LevelFillError):
            lf.parse_settings(wrong)


def test_the_pipeline_step_keeps_both_files_when_the_exchange_fails(tmp_path, scene, cameras, monkeypatch, capsys) -> None:
    from samcloud.engine import pipeline

    project = _project(tmp_path / "p", scene, packed=False)
    products = project / "products"
    cloud, scores = products / "classified" / "classified.ply", products / "classified" / "classified_scores.npz"
    planes = json.loads((products / "dense" / "surface_fusion.json").read_text(encoding="utf-8"))
    summary = SimpleNamespace(settings={"surface_fusion": planes, "depth_evidence": {"written": True}},
                              report_dir=project / "reports", record_stage=lambda *_args: None)
    before = _content(project)
    with monkeypatch.context() as patch:
        _break_replace(patch, "classified_scores.npz", PermissionError("locked"))
        pipeline._level_fill_stage(SimpleNamespace(class_set="indoor", classes_json=None), scores, cloud, summary, None,
                                   products, products / "dense")
    assert _content(project) == before
    assert "both are as before" in summary.settings["level_fill"]["error"]
    assert "Level fill failed" in capsys.readouterr().out


def test_pipeline_uses_only_evidence_of_this_run_and_fills_before_the_window_filter(tmp_path, scene, cameras) -> None:
    import inspect

    from samcloud.engine import pipeline

    project = _project(tmp_path / "p", scene, packed=False)
    products = project / "products"
    cloud, scores = products / "classified" / "classified.ply", products / "classified" / "classified_scores.npz"
    planes = json.loads((products / "dense" / "surface_fusion.json").read_text(encoding="utf-8"))
    summary = SimpleNamespace(settings={"surface_fusion": planes, "depth_evidence": {"written": False}},
                              report_dir=project / "reports", record_stage=lambda *_args: None)
    args, before = SimpleNamespace(class_set="indoor", classes_json=None), cloud.read_bytes()
    stage = lambda: pipeline._level_fill_stage(args, scores, cloud, summary, None, products, products / "dense")  # noqa: E731
    stage()
    assert cloud.read_bytes() == before and "level_fill" not in summary.settings
    summary.settings["depth_evidence"] = {"written": True}
    stage()
    info = summary.settings["level_fill"]
    assert "error" not in info and info["added_points"] > 0 and info["final_points"] == len(read_cloud(cloud))
    assert (project / "reports" / lf.REPORT_NAME).is_file()
    for function in (pipeline._finish_classification, pipeline.main):
        source = inspect.getsource(function)
        assert source.index("_indoor_cleanup_stage(") < source.index("_level_fill_stage(") < source.index("_window_filter_stage(")
