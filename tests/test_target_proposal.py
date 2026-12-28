# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Control points found without help: whole-photo search, matching by arrangement, the user's answer, GPS without RTK."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pycolmap
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from samcloud.app import application, gcp_review
from samcloud.app.state import state
from samcloud.control_points import target_proposal
from samcloud.control_points.adjustment import helmert_start_usable
from samcloud.control_points.repository import load_detections, read_control_points
from samcloud.control_points.target_match import Prior, match_points
from samcloud.control_points.target_search import find_patterns, merge_finds
from samcloud.engine import pipeline
from synthetic_scene import _camera_centres
from test_photos_without_gps import (
    CRS, SETTINGS, TARGETS, _adjust, _clicks, _control_points_route, _home_route, _mark, _model, _project, _report, _similarity,
)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


# ------------------------------------------------------------------------------------------------ patterns in a photo

def _ground(seed: int = 1) -> np.ndarray:
    return np.clip(np.random.default_rng(seed).normal(95, 6, (600, 800, 3)), 0, 255).astype(np.uint8)


def _draw(kind: str, image: np.ndarray, u: float, v: float, size: float, angle: float, white: int = 235) -> None:
    """Draw eight times larger and reduce, so that the centre is exact to a fraction of a pixel."""
    k, half = 8, int(size * 2.2)
    x0, y0 = int(u) - half, int(v) - half
    patch = cv2.resize(image[y0:y0 + 2 * half, x0:x0 + 2 * half], None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    centre = np.array([(u - x0) * k, (v - y0) * k])
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * size * k

    def shape(points: list, colour: int) -> None:
        cv2.fillPoly(patch, [np.round(np.asarray(points) @ turn.T + centre).astype(np.int32)], (colour,) * 3)

    if kind == "squares":
        shape([(0, 0), (1, 0), (1, 1), (0, 1)], 235)
        shape([(0, 0), (-1, 0), (-1, -1), (0, -1)], 235)
    elif kind == "triangles":
        shape([(0, 0), (1, 0.6), (1, -0.6)], white)
        shape([(0, 0), (-1, 0.6), (-1, -0.6)], white)
    elif kind == "line":
        shape([(-1.5, -0.15), (1.5, -0.15), (1.5, 0.15), (-1.5, 0.15)], 235)
    else:  # round target with a ring code
        shape([(-1.3, -1.3), (1.3, -1.3), (1.3, 1.3), (-1.3, 1.3)], 240)
        middle = tuple(int(value) for value in np.round(centre))
        cv2.circle(patch, middle, int(0.25 * size * k), (30,) * 3, -1)
        for start, end in ((0, 100), (150, 185), (240, 275)):
            cv2.ellipse(patch, middle, (int(0.8 * size * k),) * 2, float(np.degrees(angle)), start, end, (30,) * 3, int(0.28 * size * k))
    image[y0:y0 + 2 * half, x0:x0 + 2 * half] = cv2.resize(patch, (2 * half, 2 * half), interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("kind, size", [("squares", 9), ("squares", 16), ("squares", 60), ("triangles", 14), ("triangles", 70), ("round", 22)])
def test_a_target_is_the_best_find_and_exact(kind: str, size: float) -> None:
    image = _ground()
    _draw(kind, image, 402.3, 301.7, size, 0.4)
    _draw("line", image, 150.0, 450.0, 20, 1.1)
    best = find_patterns(cv2.GaussianBlur(image, (0, 0), 0.7))[0]
    assert best[2] > 0.7 and np.hypot(best[0] - 402.3, best[1] - 301.7) < 0.6


def test_white_paint_on_ground_that_is_almost_white_is_found() -> None:
    image = np.clip(np.random.default_rng(2).normal(212, 2, (600, 800, 3)), 0, 255).astype(np.uint8)
    _draw("triangles", image, 402.3, 301.7, 22, 0.4, white=255)
    best = find_patterns(cv2.GaussianBlur(image, (0, 0), 1.0))[0]
    assert best[2] > 0.7 and np.hypot(best[0] - 402.3, best[1] - 301.7) < 1.0


def test_lines_flowers_and_code_segments_are_no_good_targets() -> None:
    image = _ground()
    _draw("line", image, 200.0, 200.0, 25, 0.7)
    for angle in np.linspace(0, 6, 7):  # yellow blossoms
        cv2.circle(image, (int(500 + 14 * np.cos(angle)), int(200 + 14 * np.sin(angle))), 6, (90, 225, 235), -1)
    assert not len(finds := find_patterns(cv2.GaussianBlur(image, (0, 0), 0.7))) or finds[0, 2] < 0.7
    image = _ground()
    _draw("round", image, 400.0, 300.0, 24, 0.0)
    finds = find_patterns(cv2.GaussianBlur(image, (0, 0), 0.7))
    near = finds[np.hypot(finds[:, 0] - 400, finds[:, 1] - 300) < 30]
    assert np.count_nonzero(near[:, 2] > 0.7) == 1


# ------------------------------------------------------------------------------------------------ matching

def _site(count: int, *, seed: int, clutter: int = 60, missing: int = 0, layout: np.ndarray | None = None):
    """Survey, candidates of a model in any frame, and which candidate is which point."""
    rng = np.random.default_rng(seed)
    points = np.column_stack((rng.uniform(-60, 60, (count, 2)), rng.normal(0, 2, count))) if layout is None else layout
    seen = np.arange(count) >= missing
    places = np.vstack((points[seen] + rng.normal(0, 0.03, (seen.sum(), 3)),
                        np.column_stack((rng.uniform(-80, 80, (clutter, 2)), rng.normal(0, 3, clutter)))))
    scores = np.concatenate((rng.uniform(0.7, 1.0, seen.sum()), np.clip(rng.normal(0.5, 0.1, clutter), 0.3, 0.9)))
    labels = np.concatenate((np.flatnonzero(seen), np.full(clutter, -1)))
    order = np.argsort(-scores)
    cameras = np.column_stack((rng.uniform(-70, 70, (40, 2)), rng.normal(35, 1, 40)))
    model = _similarity()
    survey = {f"P{index}": xyz + [2_600_000.0, 1_200_000.0, 400.0] for index, xyz in enumerate(points)}
    move = lambda xyz: np.asarray([model * row for row in xyz])  # noqa: E731
    up = model.rotation.matrix() @ np.array([0.05, -0.04, 1.0])
    return survey, move(places[order]), scores[order], move(cameras), up / np.linalg.norm(up), labels[order]


def _right(solution, labels: np.ndarray) -> bool:
    return all(labels[index] == int(name[1:]) for name, index in solution.pairs.items())


@pytest.mark.parametrize("count, missing", [(3, 0), (4, 0), (13, 0), (13, 5)])
def test_the_arrangement_is_found_among_false_targets(count: int, missing: int) -> None:
    for seed in range(6):
        survey, places, scores, cameras, up, labels = _site(count, seed=seed, missing=missing)
        solutions = match_points(survey, places, scores, cameras, up)
        right = [item for item in solutions if _right(item, labels)]
        assert right and (count == 3 or solutions[0] is right[0]), (seed, count)
        assert max(right[0].residuals.values()) < 0.3
        assert np.cbrt(np.linalg.det(right[0].matrix[:, :3])) == pytest.approx(1 / 0.0137, rel=0.005)
        assert solutions[0].safe == (count > 3)  # three points check nothing


def test_nothing_is_called_safe_without_real_targets() -> None:
    for seed in range(12):
        for count in (3, 4, 6, 13):
            survey, places, scores, cameras, up, _ = _site(count, seed=100 + seed, missing=count, clutter=80)
            assert not any(item.safe for item in match_points(survey, places, scores, cameras, up))


def test_a_mirrored_arrangement_is_not_accepted() -> None:
    survey, places, scores, cameras, up, labels = _site(6, seed=3, clutter=0)
    mirrored = {name: xyz * [-1.0, 1.0, 1.0] for name, xyz in survey.items()}
    assert not any(len(item.pairs) > 3 or item.safe for item in match_points(mirrored, places, scores, cameras, up))
    # seen from below every flat arrangement is its own mirror image: only the cameras tell
    assert match_points(survey, places, scores, cameras, up)[0].safe


def test_an_almost_equal_sided_triangle_offers_the_other_turns() -> None:
    angles = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
    layout = np.column_stack((50 * np.cos(angles), 50 * np.sin(angles), [0.0, 0.05, -0.05]))
    survey, places, scores, cameras, up, labels = _site(3, seed=5, clutter=10, layout=layout)
    solutions = match_points(survey, places, scores, cameras, up)
    assert not solutions[0].safe and len(solutions) >= 3 and any(_right(item, labels) for item in solutions[:3])
    with_fourth = np.vstack((layout, [20.0, 5.0, 0.4]))
    survey, places, scores, cameras, up, labels = _site(4, seed=5, clutter=10, layout=with_fourth)
    best = match_points(survey, places, scores, cameras, up)[0]
    assert best.safe and _right(best, labels)


def test_the_gps_makes_three_points_certain() -> None:
    survey, _, scores, _, _, labels = _site(3, seed=7)
    rng = np.random.default_rng(7)
    places = np.where((labels >= 0)[:, None], 0.0, np.column_stack((rng.uniform(-80, 80, (len(labels), 2)), rng.normal(0, 3, len(labels)))))
    for index in np.flatnonzero(labels >= 0):
        places[index] = survey[f"P{labels[index]}"] - [2_600_000.0, 1_200_000.0, 400.0]
    moved = places + [4.0, -6.0, 95.0]  # as the GPS of the cameras puts the model
    survey = {name: xyz - [2_600_000.0, 1_200_000.0, 400.0] for name, xyz in survey.items()}
    cameras = np.column_stack((rng.uniform(-70, 70, (40, 2)), np.full(40, 130.0)))
    best = match_points(survey, moved, scores, cameras, np.array([0.0, 0.0, 1.0]), prior=Prior())[0]
    assert best.safe and _right(best, labels)
    np.testing.assert_allclose(best.matrix[:, 3], [-4.0, 6.0, -95.0], atol=0.01)


# ------------------------------------------------------------------------------------------------ a whole project

FOUND = ("T1", "T2", "T3", "T4", "T5", "T6", "T7")


def _with_ground(directory: Path) -> Path:
    """The synthetic flight has few points of random height; a real model has a surface around every target."""
    reconstruction, rng = pycolmap.Reconstruction(directory), np.random.default_rng(11)
    width = np.ptp([image.projection_center() for image in reconstruction.images.values()], axis=0).max()
    move = (lambda xyz: _similarity() * xyz) if width < 5 else (lambda xyz: xyz)  # noqa: E731 - model without or with scale
    ground = [move(xyz + [*rng.uniform(-3, 3, 2), 0.0]) for xyz in TARGETS.values() for _ in range(40)]
    tracks = [pycolmap.Track() for _ in ground]
    for image_id, image in reconstruction.images.items():
        for index, xyz in enumerate(ground):
            uv = reconstruction.cameras[image.camera_id].img_from_cam(image.cam_from_world() * xyz)
            if uv is not None and 0 < uv[0] < 2000 and 0 < uv[1] < 1500:
                image.points2D.append(pycolmap.Point2D(np.asarray(uv)))
                tracks[index].add_element(image_id, image.num_points2D() - 1)
    for xyz, track in zip(ground, tracks, strict=True):
        if track.length() > 1:
            reconstruction.add_point3D(xyz, track)
    reconstruction.write(directory)
    return directory


def _finds(names: tuple[str, ...], *, clutter: int = 25) -> dict[str, np.ndarray]:
    """What the search returns for the synthetic flight: real targets in every photo that shows them, and false ones."""
    rng, rows = np.random.default_rng(8), {f"image_{index:02d}.jpg": [] for index in range(1, 15)}
    for index, name in enumerate(names):
        for item in _clicks(TARGETS[name], 60 + index, noise=0.2):
            rows[item["image"]].append((item["u"], item["v"], 0.9, 9.0, 0.0))
    for index in range(clutter):  # things on the ground that look like a target
        for item in _clicks(np.array([*rng.uniform(-45, 45, 2), 0.0]), 90 + index, noise=0.4):
            rows[item["image"]].append((item["u"], item["v"], rng.uniform(0.4, 0.7), 9.0, 0.0))
    for name in rows:
        rows[name] += [(rng.uniform(20, 1980), rng.uniform(20, 1480), 0.6, 9.0, 0.0) for _ in range(20)]
    return {name: np.asarray(values, dtype=float) for name, values in rows.items()}


def _searched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...]) -> Path:
    project = _project(tmp_path / "flight")
    monkeypatch.setattr(target_proposal, "search_photos", lambda *_args, **_kwargs: _finds(names))
    assert _adjust(project, _with_ground(_model(project / "products" / "sparse" / "pre_gcp"))) is None
    monkeypatch.setattr(state, "active_project_directory", project)
    gcp_review._marking_model.cache_clear()
    return project


@pytest.fixture
def proposed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return _searched(tmp_path, monkeypatch, FOUND)


def _payload() -> dict:
    return json.loads(application.control_point_markers().body)


def _continues(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    started: list[Path] = []
    monkeypatch.setattr(state.processing, "continue_after_control_points", started.append)
    return started


def test_finds_of_many_photos_become_places_of_the_model(tmp_path: Path) -> None:
    reconstruction = pycolmap.Reconstruction(_with_ground(_model(tmp_path / "model")))
    best = merge_finds(reconstruction, _finds(FOUND))[:len(FOUND)]
    places = np.asarray([item.xyz for item in best])
    for name in FOUND:
        off = np.linalg.norm(places - _similarity() * TARGETS[name], axis=1).min() / 0.0137
        assert off < 0.05, name


def test_the_run_shows_what_it_found_and_waits(proposed: Path) -> None:
    payload = _payload()
    assert payload["proposal"]["safe"] and payload["proposal"]["matched"] == 7 and payload["proposal"]["total"] == 13
    assert payload["marks_ready"] is False and "found 7 of 13 control points" in payload["message"] and "fits clearly" in payload["message"]
    markers = {marker["name"]: marker for marker in payload["markers"]}
    assert markers["T1"]["light"] == "green" and markers["T1"]["errors"]["total_m"] < 0.1 and markers["T9"]["light"] == "none"
    assert all(photo["reprojected_u"] is not None for photo in markers["T1"]["photos"])
    assert {photo["kind"] for photo in markers["T9"]["photos"]} == {"predicted"}  # where the others have to be
    with pytest.raises(ValueError, match="found 7 of 13"):  # going on needs the answer first
        state.processing.continue_after_control_points(proposed)


def test_confirming_places_the_model(proposed: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started = _continues(monkeypatch)
    assert application.decide_control_point_proposal({"accept": True}).status_code == 202
    assert started == [proposed] and gcp_review.marks_ready(proposed)
    model = _adjust(proposed, proposed / "products" / "sparse" / "pre_gcp")
    report = _report(proposed)
    assert model is not None and report["gate"]["passed"]
    good = {point["name"]: point["error_3d_m"] for point in report["points"] if point["enabled"]}
    assert set(good) == set(FOUND) and max(good.values()) < 0.05


def test_a_confirmation_that_cannot_start_stays_open(proposed: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def busy(_project: Path) -> None:
        raise ValueError("already running")

    monkeypatch.setattr(state.processing, "continue_after_control_points", busy)
    assert application.decide_control_point_proposal({"accept": True}).status_code == 409
    assert _payload()["proposal"]["matched"] == 7


def test_refusing_shows_the_next_proposal_and_then_marking_by_hand(proposed: Path) -> None:
    others = _payload()["proposal"]["others"]
    for _ in range(others + 1):
        assert application.decide_control_point_proposal({"accept": False}).status_code == 200
    payload = _payload()
    assert "proposal" not in payload and "no further proposal" in payload["message"] and "Mark at least 3" in payload["message"]
    assert not any(entry["observations"] for entry in load_detections(proposed / "control_points" / "detections.json").values())
    assert application.decide_control_point_proposal({"accept": False}).status_code == 409
    for index, name in enumerate(("T1", "T2", "T3", "T4"), start=1):
        _mark(proposed, name, _clicks(TARGETS[name], index)[:3])
    assert gcp_review.marks_ready(proposed) and _adjust(proposed, proposed / "products" / "sparse" / "pre_gcp") is not None


def test_refusing_keeps_clicks_that_are_switched_off(proposed: Path) -> None:
    path = proposed / "control_points" / "detections.json"
    clicks = _clicks(TARGETS["T2"], 3)[:2]
    _mark(proposed, "T2", clicks)
    for click in clicks:
        application.toggle_control_point_observation({"name": "T2", "image": click["image"], "enabled": False})
    application.decide_control_point_proposal({"accept": False})
    kept = [item for item in load_detections(path)["T2"]["observations"] if item["source"] == "manual"]
    assert [item["image"] for item in kept] == [click["image"] for click in clicks] and not any(item["enabled"] for item in kept)


def test_single_points_can_be_corrected_left_out_and_added(proposed: Path) -> None:
    path = proposed / "control_points" / "detections.json"
    before = load_detections(path)["T2"]["observations"]
    _mark(proposed, "T2", [{**{key: before[0][key] for key in ("image", "u", "v")}, "u": before[0]["u"] + 2.0}])
    assert len(load_detections(path)["T2"]["observations"]) == len(before)  # the same target, clicked more exactly
    wrong = _clicks(TARGETS["T3"] + [6.0, 0.0, 0.0], 5)
    _mark(proposed, "T3", wrong[:1])
    entry = load_detections(path)["T3"]
    assert [item["source"] for item in entry["observations"]] == ["manual"] and not entry.get("proposed")
    assert _payload()["proposal"]["matched"] == 6
    _mark(proposed, "T3", _clicks(TARGETS["T3"], 5)[:3])
    assert _payload()["proposal"]["matched"] == 7
    application.toggle_control_point_marker({"name": "T5", "enabled": False})
    _mark(proposed, "T9", _clicks(TARGETS["T9"], 9)[:3])
    payload = _payload()
    assert payload["proposal"]["matched"] == 7 and next(item for item in payload["markers"] if item["name"] == "T5")["light"] == "none"


def test_three_points_are_shown_as_uncertain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _searched(tmp_path, monkeypatch, ("T1", "T2", "T3"))
    payload = _payload()
    assert payload.get("proposal") is None or not payload["proposal"]["safe"]


def test_nothing_found_and_a_failed_search_lead_to_marking_by_hand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(target_proposal, "search_photos", lambda *_args, **_kwargs: {})
    project = _project(tmp_path / "flight")
    model = _model(project / "products" / "sparse" / "pre_gcp")
    assert _adjust(project, model) is None
    monkeypatch.setattr(state, "active_project_directory", project)
    assert "found no targets" in _payload()["message"]

    def broken(*_args, **_kwargs):
        raise RuntimeError("no memory")

    (project / "control_points" / "target_proposals.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(target_proposal, "search_photos", broken)
    assert _adjust(project, model) is None and "Mark at least 3" in _payload()["message"]


def test_other_coordinates_make_the_proposal_void(proposed: Path) -> None:
    csv = proposed / "control_points" / "control_points.csv"
    text = csv.read_text(encoding="utf-8")
    csv.write_text(text.replace("T9", "T99"), encoding="utf-8")
    proposals = target_proposal.load_proposals(proposed / "control_points")
    reconstruction = pycolmap.Reconstruction(proposed / "products" / "sparse" / "pre_gcp")
    assert proposals["key"] != target_proposal.proposal_key(read_control_points(csv), reconstruction)


@pytest.mark.anyio
@pytest.mark.parametrize("language, seen, answer", [("en", "found 7 of 13 control points", "Correct, continue"),
                                                    ("de", "hat 7 von 13 Passpunkten selbst", "Stimmt, weiterrechnen")])
async def test_both_pages_show_the_proposal(proposed: Path, monkeypatch: pytest.MonkeyPatch, language: str, seen: str, answer: str) -> None:
    from conftest import use_language
    from samcloud.app.pages.gcp_review import _workspace_html

    use_language(monkeypatch, language)
    async with user_simulation(root=lambda: None) as user:
        ui.page("/control-points")(_control_points_route)
        ui.page("/")(_home_route)
        await user.open("/control-points")
        await user.should_see(seen)
        assert answer in _workspace_html()
        await user.open("/")
        await user.should_see(seen)


# ------------------------------------------------------------------------------------------------ GPS without RTK

def test_three_checkpoints_start_the_adjustment_when_the_gps_agrees() -> None:
    spread = np.array([[0.0, 0.0], [80.0, 0.0], [10.0, 60.0]])
    good = {"inliers": ["A", "B", "C"], "scale": 1.004, "rotation_deg": 0.8, "rms_m": 0.05}
    assert helmert_start_usable(good, 3, spread)[0]
    for change in ({"scale": 1.05}, {"rotation_deg": 5.0}, {"rms_m": 0.8}):
        assert not helmert_start_usable({**good, **change}, 3, spread)[0]
    assert not helmert_start_usable(good, 4, spread)[0]  # a fourth one disagrees
    assert not helmert_start_usable(good, 3, spread * [1.0, 0.05])[0]


def _project_with_wrong_gps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...]) -> tuple[Path, Path]:
    """Cameras 100 m too high and some metres beside: the predicted windows miss every target."""
    from samcloud.control_points.georeference import coordinates_to_ecef, enu_rotation_at_ecef
    from synthetic_scene import make_scene

    project = _project(tmp_path / "flight", {name: TARGETS[name] for name in names})
    model = make_scene(tmp_path / "scene").model_dir
    reconstruction = pycolmap.Reconstruction(model)
    target = project / "products" / "sparse" / "pre_gcp"
    target.mkdir(parents=True)
    reconstruction.write(target)
    _with_ground(target)
    (project / "products" / "gps_ref.txt").write_text("reference\n", encoding="utf-8")
    from test_photos_without_gps import ORIGIN

    origin = coordinates_to_ecef(ORIGIN[None], CRS)[0]
    axes = enu_rotation_at_ecef(origin)
    monkeypatch.setattr(pipeline, "ensure_text_model", lambda *_args: None)
    monkeypatch.setattr(pipeline, "fit_enu_to_ecef", lambda *_args: {  # what the wrong GPS says
        "scale": 1.0, "rotation": axes.T.tolist(), "translation": (origin + axes.T @ np.array([4.0, -3.0, 100.0])).tolist(),
        "residual_m": {"mean": 2.0}})
    return project, target


@pytest.mark.parametrize("names", [("T1", "T2", "T3"), ("T1", "T2", "T3", "T4"), tuple(TARGETS)])
def test_a_wrong_gps_height_is_found_in_the_whole_photos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...]) -> None:
    project, target = _project_with_wrong_gps(tmp_path, monkeypatch, names)
    monkeypatch.setattr(target_proposal, "search_photos", lambda *_args, **_kwargs: _finds(names))
    adjusted = _adjust(project, target)
    report = _report(project)
    assert adjusted is not None, report["gate"]
    datum = report["height_datum"]
    assert datum["whole_photo_search"] and datum["height_offset_m"] == pytest.approx(100.0, abs=0.3)
    assert datum.get("no_check", False) == (len(names) == 3)
    good = [point["error_3d_m"] for point in report["points"] if point["enabled"]]
    assert len(good) == len(names) and max(good) < 0.05


def test_three_points_marked_by_hand_correct_a_wrong_gps_height(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing is found, neither in the windows nor in the whole photos: the clicks of the user have to be enough."""
    from samcloud.control_points.manual_marks import unmarked_detections
    from samcloud.control_points.repository import save_detections

    project, target = _project_with_wrong_gps(tmp_path, monkeypatch, tuple(TARGETS))
    monkeypatch.setattr(target_proposal, "search_photos", lambda *_args, **_kwargs: {})
    detections = unmarked_detections(read_control_points(project / "control_points" / "control_points.csv"), {})
    for index, name in enumerate(("T1", "T2", "T3"), start=1):
        detections[name]["observations"] = [{**click, "source": "manual", "enabled": True} for click in _clicks(TARGETS[name], index)[:4]]
    save_detections(project / "control_points" / "detections.json", detections)
    assert _adjust(project, target) is not None
    report = _report(project)
    datum = report["height_datum"]
    assert datum["marked_by_hand"] and datum["no_check"] and datum["height_offset_m"] == pytest.approx(100.0, abs=0.5)
    assert max(point["error_3d_m"] for point in report["points"] if point["enabled"]) < 0.05
