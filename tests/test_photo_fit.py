# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""samcloud.bim.photo_fit on a synthetic box room: double walls with a window, photographed by pinhole cameras.

The "photos" are rendered from a TRUE plan with the realism rasteriser (depth = true z-buffer plus noise, SAM labels =
true face groups, photo edges = visible true model edges with their normal orientation).  The plan that is fitted
differs from the truth in controlled ways (the north wall 5 cm / 7 cm / 30 cm too far in).  Coordinates avoid pixel
and cell borders; no GPU, no real project.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from samcloud.assistant.visual import realism
from samcloud.bim import photo_fit
from samcloud.bim.photo_fit import PlanInputs, PhotoFitSettings, refine_plan
from samcloud.dxf.las_source import Frame
from samcloud.dxf.levels import Level
from samcloud.ortho.vector.indoor import Opening
from samcloud.tools.class_audit.cameras import View

X0, X1, Y0, Y1, T = 0.013, 4.043, 0.021, 3.191, 0.197
WIN_L, WIN_R = 1.213, 2.317
CEILING = 2.53
NORTH = "wall:W003|0"  # room-side face of the north wall run
LABEL_OF_GROUP = {"wall": 2, "ceiling": 3, "floor": 4, "opening": 6}
IDENTITY = lambda points: np.asarray(points, dtype=np.float64)  # noqa: E731 - plan frame = camera frame
# production-like parameters; no hold-out unless a test asks for it, short time cap irrelevant on 160 px photos
SETTINGS = PhotoFitSettings(enabled=True, holdout_every=5, max_seconds_per_level=120.0, standard_thickness=False)


# --------------------------------------------------------------------------------------------------------- plan
def _piece(face, face_b, kind="exterior"):
    return {"face": [list(p) for p in face], "face_b": [list(p) for p in face_b], "thickness": T, "kind": kind,
            "evidence": "face", "solid_normal": [0.0, 0.0]}


def _plan(north_dy: float = 0.0) -> PlanInputs:
    yn = Y1 + north_dy
    pieces = [
        _piece([(X0 - T, Y0), (WIN_L, Y0)], [(X0 - T, Y0 - T), (WIN_L, Y0 - T)]),  # south, left of the window
        _piece([(WIN_R, Y0), (X1 + T, Y0)], [(WIN_R, Y0 - T), (X1 + T, Y0 - T)]),  # south, right of the window
        _piece([(X0 - T, yn), (X1 + T, yn)], [(X0 - T, yn + T), (X1 + T, yn + T)]),  # north
        _piece([(X0, Y0 - T), (X0, yn + T)], [(X0 - T, Y0 - T), (X0 - T, yn + T)]),  # west
        _piece([(X1, Y0 - T), (X1, yn + T)], [(X1 + T, Y0 - T), (X1 + T, yn + T)]),  # east
    ]
    room = box(X0, Y0, X1, yn)
    body = box(X0 - T, Y0 - T, X1 + T, yn + T).difference(room).difference(box(WIN_L, Y0 - T, WIN_R, Y0))
    assert isinstance(body, Polygon) and body.is_valid
    width = WIN_R - WIN_L
    centre = (0.5 * (WIN_L + WIN_R), Y0 - 0.5 * T)
    window = Opening("WINDOW", centre, width, 0.0, T, sill_m=0.93, head_m=2.11, height_source="refined")
    ring = [list(p) for p in body.exterior.coords[:-1]]
    layers = {
        "A-WALL": [{"type": "polyline", "points": ring, "closed": True, "holes": []}],
        "A-AREA": [{"type": "polyline", "points": [list(p) for p in room.exterior.coords[:-1]], "closed": True, "holes": []}],
        "A-WIND": [{"type": "insert", "name": "WINDOW", "point": [WIN_L, Y0], "rotation": 0.0, "xscale": width, "yscale": T,
                    "_opening_center": list(centre), "_on_face": True}],
        "A-ANNO": [{"type": "text", "text": "Zimmer", "point": [2.0, 1.6], "height": 0.12, "rotation": 0.0}],
    }
    return PlanInputs(layers, [window], [room], pieces, [body], [], 1.0, 0.0, CEILING)


# ------------------------------------------------------------------------------------------------------ cameras
def _look_at(center, target, index, name, width=160, height=120, focal=110.0):
    center = np.asarray(center, float)
    forward = np.asarray(target, float) - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.vstack([right, down, forward])
    return View(index, name, rotation, -rotation @ center, focal, focal, width / 2.0 + 0.13, height / 2.0 - 0.21, width, height)


def _north_views(count: int = 10) -> list[View]:
    """Cameras spread over the south half of the room, all looking at the north wall (each its own station)."""
    views = []
    for index in range(count):
        x = 0.61 + 2.83 * (index + 0.37) / count
        y = 0.43 + 0.37 * math.sin(1.3 * index + 0.2)
        z = 1.21 + 0.33 * math.cos(1.7 * index)
        target = (0.47 + 3.1 * ((index * 0.61 + 0.23) % 1.0), Y1, 1.03 + 0.41 * math.sin(index))
        views.append(_look_at((x, y, z), target, index, f"v{index:03d}"))
    return views


def _truth_raster(truth: PlanInputs, view: View, *, noise_m: float = 0.003, seed: int = 0) -> realism.ViewRaster:
    geometry = photo_fit._PlanModel(truth).geometry({})
    model = realism._Model(geometry, "indoor", {})
    cam = realism._Cam.of(view)
    height, width = int(view.height), int(view.width)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    cbuf = np.full((height, width), -1, dtype=np.int32)
    realism._render(model, cam, (height, width), 1.0, 1.0, 0.45, zbuf, cbuf, (0, 0, width, height))
    rng = np.random.default_rng(seed + view.index)
    depth = np.where(np.isfinite(zbuf), zbuf + rng.normal(0.0, noise_m, zbuf.shape), 0.0).astype(np.float32)
    face = realism._decode(model, cbuf)
    labels = np.zeros((height, width), dtype=np.int16)
    for position, group in enumerate(model.face_group.tolist()):
        labels[face == position] = LABEL_OF_GROUP.get(group, 0)
    mask = np.zeros((height, width), dtype=bool)
    orientation = np.zeros((height, width), dtype=np.float32)
    for a, b in model.edges:
        pa, pb = a @ cam.R.T + cam.t, b @ cam.R.T + cam.t
        if pa[2] < 0.05 or pb[2] < 0.05:
            continue
        ua, va = cam.fx * pa[0] / pa[2] + cam.cx, cam.fy * pa[1] / pa[2] + cam.cy
        ub, vb = cam.fx * pb[0] / pb[2] + cam.cx, cam.fy * pb[1] / pb[2] + cam.cy
        angle = math.atan2(ub - ua, -(vb - va)) % math.pi
        for t in np.linspace(0.0, 1.0, 240):
            p = pa + t * (pb - pa)
            u, v = cam.fx * p[0] / p[2] + cam.cx, cam.fy * p[1] / p[2] + cam.cy
            iu, iv = int(u), int(v)
            if 0 <= iu < width and 0 <= iv < height and p[2] <= zbuf[iv, iu] + 0.03:
                mask[iv, iu] = True
                orientation[iv, iu] = angle
    return realism.ViewRaster(edge_mask=mask, orientation=orientation, depth=depth, labels=labels, has_labels=True)


def _rasters(truth: PlanInputs, views: list[View]) -> dict[str, realism.ViewRaster]:
    return {view.name: _truth_raster(truth, view) for view in views}


def _run(tmp_path, north_dy: float, settings: PhotoFitSettings = SETTINGS, views: list[View] | None = None, **kwargs):
    views = views if views is not None else _north_views()
    plan = _plan()
    result = refine_plan(tmp_path, plan, settings=settings, views=views, rasters=_rasters(_plan(north_dy), views),
                         transform=IDENTITY, report_dir=tmp_path / "reports", level_id="level_1", **kwargs)
    return plan, result


def _element(result, key=NORTH):
    return result.report["elements"][key]


# --------------------------------------------------------------------------------------------------------- tests
def test_wall_offset_by_5cm_is_corrected_and_the_room_follows(tmp_path):
    plan, result = _run(tmp_path, 0.05)
    assert result.applied and result.status == "ok"
    north = _element(result)
    assert north["accepted"] and north["views_fit"] >= 3
    assert north["move_m"] == pytest.approx(0.05, abs=0.015)
    assert north["after"]["loss"] < north["before"]["loss"]
    moved = north["move_m"]
    face = np.asarray(result.wall_pieces[2]["face"])
    assert np.allclose(face[:, 1], Y1 + moved, atol=1e-4)  # report rounds to 0.1 mm
    assert np.allclose(np.asarray(result.wall_pieces[2]["face_b"])[:, 1] - face[:, 1], T)  # one face seen: thickness kept
    room = result.rooms[0]
    assert room.is_valid and room.bounds[3] == pytest.approx(float(face[0, 1]), abs=1e-9)
    assert room.bounds[:3] == pytest.approx((X0, Y0, X1), abs=1e-9)
    assert result.wall_bodies[0].is_valid
    assert result.layers["A-AREA"][0]["points"] == [list(map(float, p)) for p in room.exterior.coords[:-1]]
    assert result.walls["wall:W003"]["mode"] == "rigid"
    # walls that are already right stay where they are (also the obliquely seen east / west walls)
    for key, row in result.report["elements"].items():
        if key != NORTH:
            assert row["move_m"] == 0.0, (key, row)
    stored = json.loads((tmp_path / "reports" / "photo_fit.json").read_text(encoding="utf-8"))
    assert stored["levels"]["level_1"]["elements"][NORTH]["accepted"] is True


def test_30cm_outlier_evidence_is_rejected_not_clamped(tmp_path):
    plan, result = _run(tmp_path, 0.30)
    north = _element(result)
    assert not north["accepted"] and north["reason"] == "exceeds_max_shift" and north["move_m"] == 0.0
    if result.applied:
        assert np.allclose(np.asarray(result.wall_pieces[2]["face"])[:, 1], Y1)
    assert "wall:W003" not in result.walls


def test_max_shift_is_respected(tmp_path):
    tight = replace(SETTINGS, max_shift_m=0.05)
    _plan_a, result = _run(tmp_path, 0.07, settings=tight)
    assert _element(result)["reason"] == "exceeds_max_shift" and _element(result)["move_m"] == 0.0
    assert all(abs(row["move_m"]) <= 0.05 for row in result.report["elements"].values())
    _plan_b, result = _run(tmp_path, 0.07)
    north = _element(result)
    assert north["accepted"] and north["move_m"] == pytest.approx(0.07, abs=0.015)
    assert all(abs(row["move_m"]) <= SETTINGS.max_shift_m + 1e-9 for row in result.report["elements"].values())
    assert abs(float(np.asarray(result.wall_pieces[2]["face"])[0, 1]) - Y1) <= SETTINGS.max_shift_m + 1e-9


def test_fewer_than_min_views_leaves_the_plan_unchanged(tmp_path):
    views = _north_views()[:2]
    plan, result = _run(tmp_path, 0.05, settings=replace(SETTINGS, holdout_every=0), views=views)
    assert not result.applied and result.status == "no_change"
    assert _element(result)["reason"] == "few_views" and _element(result)["move_m"] == 0.0
    assert result.layers is None and result.wall_pieces is None


def test_switch_off_keeps_the_plan_byte_identical(tmp_path, monkeypatch):
    from samcloud.bim.plan_model import build_plan_model, save_plan_model
    from samcloud.ortho import plan as ortho_plan

    level = Level("level_1", "1", 0.0, CEILING, 0, 1.0, False)
    frame = Frame(np.zeros(3))

    def serialised(item: PlanInputs, directory) -> bytes:
        model = build_plan_model(project_name="synthetic", level=level, frame=frame, units_per_metre=1.0, layers=item.layers,
                                 openings=list(item.openings), rooms=[(polygon, "Zimmer") for polygon in item.rooms],
                                 wall_pieces=item.wall_pieces, wall_bodies=list(item.wall_bodies))
        return save_plan_model(model, directory).read_bytes()

    overlay = tmp_path / "overlay.yml"
    overlay.write_text("photo_refine:\n  enabled: true\n", encoding="utf-8")
    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(overlay))
    assert photo_fit.load_photo_fit_settings().enabled and photo_fit.photo_fit_fingerprint() is not None
    monkeypatch.setenv(photo_fit.ENV_SWITCH, "0")  # the A/B switch wins over the configuration
    assert not photo_fit.load_photo_fit_settings().enabled and photo_fit.photo_fit_fingerprint() is None
    plan = _plan()
    pristine = copy.deepcopy(plan)
    before = serialised(plan, tmp_path / "before")
    assert refine_plan(tmp_path, plan, settings=photo_fit.load_photo_fit_settings(), views=_north_views(), transform=IDENTITY) is None
    fitted = ortho_plan._photo_fit_plan(tmp_path, level, frame, 1.0, 1.0, plan.layers, plan.openings, plan.rooms, plan.wall_pieces,
                                        plan.wall_bodies, [])
    assert fitted is None
    after = serialised(plan, tmp_path / "after")
    assert after == before
    assert plan.layers == pristine.layers and plan.wall_pieces == pristine.wall_pieces
    assert [room.wkt for room in plan.rooms] == [room.wkt for room in pristine.rooms]
    assert not (tmp_path / "reports").exists()


def test_invariant_failure_discards_all_overrides(tmp_path):
    original = _plan()

    def check(item: PlanInputs):
        if item.wall_pieces == original.wall_pieces:
            return []
        return [{"rule": "wall_in_door", "opening": "O001", "reason": "synthetic failure"}]

    plan, result = _run(tmp_path, 0.05, plan_check=check)
    assert not result.applied and result.status == "invariant_failed"
    assert result.layers is None and result.rooms is None and result.wall_pieces is None
    assert result.report["invariant_failures"] == ["wall_in_door: O001"]
    assert plan.wall_pieces == original.wall_pieces  # the inputs were never mutated


def test_real_plan_invariants_pass_for_a_good_fit(tmp_path):
    level = Level("level_1", "1", 0.0, CEILING, 0, 1.0, False)
    check = photo_fit.default_plan_check(tmp_path, level, Frame(np.zeros(3)))
    assert check(_plan()) == []
    _plan_a, result = _run(tmp_path, 0.05, plan_check=check)
    assert result.applied and "invariant_failures" not in result.report


def test_held_out_views_are_reported_separately(tmp_path):
    _plan_a, result = _run(tmp_path, 0.05)
    views = result.report["views"]
    assert views["holdout"] == 2 and views["fit"] == 8 and views["holdout_stations"] == 2
    holdout = _element(result)["holdout"]
    assert holdout is not None and holdout["stations"] >= 1
    assert holdout["after"] < holdout["before"] and holdout["gain"] > 0
    summary = result.report["summary"]["holdout"]
    assert summary["views"] == 2 and summary["elements_measured"] >= 1 and summary["gain_total"] > 0


def test_time_cap_keeps_the_best_accepted_state(tmp_path, monkeypatch):
    clock = {"t": 0.0}
    monkeypatch.setattr(photo_fit, "_now", lambda: clock["t"])
    original = realism.RealismState.update_geometry

    def slow(self, geometry):  # every re-measure "takes" 60 s
        clock["t"] += 60.0
        return original(self, geometry)

    monkeypatch.setattr(realism.RealismState, "update_geometry", slow)
    settings = replace(SETTINGS, max_seconds_per_level=100.0, min_shift_m=1e-4, min_gain=0.0)
    _plan_a, result = _run(tmp_path, 0.05, settings=settings)
    assert result.report["timed_out"] is True
    assert result.applied and result.status == "timeout_partial"
    assert _element(result)["move_m"] == pytest.approx(0.05, abs=0.015)  # accepted in the first pass, kept

    clock["t"] = 0.0
    _plan_b, result = _run(tmp_path, 0.05, settings=replace(settings, max_seconds_per_level=50.0))
    assert result.report["timed_out"] is True and not result.applied and result.status == "timeout"
    assert all(row["move_m"] == 0.0 for row in result.report["elements"].values())


def test_glass_and_cube_borders_never_give_depth(tmp_path):
    raster = realism.ViewRaster(edge_mask=np.ones((60, 80), bool), orientation=np.zeros((60, 80), np.float32),
                                depth=np.full((60, 80), 2.37, np.float32), labels=np.full((60, 80), 2, np.int16), has_labels=True)
    raster.labels[20:30, 30:40] = 6  # window
    mirror = np.zeros((120, 160), bool)
    mirror[90:100, 10:30] = True  # mirror mask at full resolution
    masked = photo_fit.mask_raster(raster, exclude_codes=photo_fit.label_codes(["window"]), mirror=mirror, cube_face=True,
                                   settings=SETTINGS)
    assert photo_fit.label_codes(["window"]) == {6}
    assert (masked.depth[20:30, 30:40] == 0).all() and (masked.depth[45:50, 5:15] == 0).all()
    assert not masked.edge_mask[46:49, 6:14].any()  # reflections are no edges
    assert (masked.depth[:2] == 0).all() and (masked.labels[:, -2:] == -1).all() and not masked.edge_mask[-1].any()
    assert masked.depth[10, 60] == pytest.approx(2.37) and masked.edge_mask[10, 60]
    assert (raster.depth == np.float32(2.37)).all()  # the input raster is untouched
    flat = photo_fit.mask_raster(raster, exclude_codes=set(), mirror=None, cube_face=False, settings=SETTINGS)
    assert (flat.depth == np.float32(2.37)).all()


def test_correct_plan_is_left_unchanged(tmp_path):
    _plan_a, result = _run(tmp_path, 0.0)
    assert not result.applied and result.status == "no_change"
    assert all(row["move_m"] == 0.0 for row in result.report["elements"].values())


def test_depth_is_centred_on_the_realism_buffer_pixels():
    # an oblique plane: depth linear in x; the realism buffer pixel i (step 2) sits at working x = 2 i + 1
    xs = np.arange(40, dtype=np.float64)
    depth = np.tile(2.0 + 0.05 * (xs + 0.5), (30, 1)).astype(np.float32)  # value at the pixel centre x + 0.5
    depth[:, 25:] += 1.0  # a depth jump between x = 24 and 25
    centred = photo_fit.centre_depth(depth, 2)
    sub = centred[::2, ::2]
    assert sub[3, 4] == pytest.approx(2.0 + 0.05 * (2 * 4 + 1), abs=1e-6)  # exactly the buffer pixel centre
    assert centred[5, 24] == 0.0  # the block across the jump is invalid, never a mixed depth
    assert photo_fit.centre_depth(depth, 1) is depth


def test_window_jamb_follows_the_photo_edges_and_the_wall_end_follows(tmp_path):
    truth = _plan()
    pieces = copy.deepcopy(truth.wall_pieces)
    for key in ("face", "face_b"):
        pieces[0][key][1][0] = WIN_L - 0.04  # the window is 4 cm wider on the left
    window = truth.openings[0]
    truth = replace(truth, wall_pieces=pieces, openings=[replace(window, center=(window.center[0] - 0.02, window.center[1]), width=window.width + 0.04)])
    views = []
    for index in range(10):
        centre = (0.71 + 2.63 * (index + 0.37) / 10, 2.43 + 0.31 * math.sin(1.3 * index + 0.2), 1.31 + 0.27 * math.cos(1.7 * index))
        target = (1.15 + 1.3 * ((index * 0.61 + 0.23) % 1.0), Y0, 1.33 + 0.31 * math.sin(index))
        views.append(_look_at(centre, target, index, f"s{index:03d}"))
    plan = _plan()
    result = refine_plan(tmp_path, plan, settings=SETTINGS, views=views, rasters=_rasters(truth, views), transform=IDENTITY)
    assert result.applied
    left, right = result.report["elements"]["jamb:O001L"], result.report["elements"]["jamb:O001R"]
    assert left["accepted"] and -0.04 - 0.015 <= left["move_m"] <= -0.01  # toward the true jamb (edges only: prior shrinks it)
    assert right["move_m"] == 0.0
    fitted = result.opening_objects[0]
    assert fitted.width == pytest.approx(window.width - left["move_m"], abs=1e-4)
    assert fitted.center[0] == pytest.approx(window.center[0] + 0.5 * left["move_m"], abs=1e-4)
    assert float(np.asarray(result.wall_pieces[0]["face"])[1, 0]) == pytest.approx(fitted.center[0] - 0.5 * fitted.width, abs=1e-6)
    assert result.openings["O001"]["width_delta_m"] == pytest.approx(-left["move_m"], abs=1e-4)


def _with_partition(thickness: float, shift: float = 0.0) -> PlanInputs:
    plan = _plan()
    x = 2.013 + shift
    piece = {"face": [[x, 0.813], [x, 2.407]], "face_b": [[x + thickness, 0.813], [x + thickness, 2.407]], "thickness": thickness,
             "kind": "interior", "evidence": "face", "solid_normal": [0.0, 0.0]}
    return replace(plan, wall_pieces=plan.wall_pieces + [piece])


def _partition_views() -> list[View]:
    views = []
    for index in range(12):
        side = -1 if index % 2 == 0 else 1
        centre = (2.06 + side * (1.1 + 0.3 * math.sin(index)), 0.6 + 2.0 * (index + 0.37) / 12, 1.3 + 0.2 * math.cos(1.7 * index))
        target = (2.07, 1.0 + 1.2 * ((index * 0.61 + 0.23) % 1.0), 1.2 + 0.3 * math.sin(index))
        views.append(_look_at(centre, target, index, f"c{index:03d}"))
    return views


def test_two_seen_faces_change_the_thickness_to_a_standard_or_move_rigidly(tmp_path, monkeypatch):
    monkeypatch.setattr(photo_fit, "_standard_thicknesses", lambda: {"interior_m": [0.10, 0.12, 0.125, 0.15], "exterior_m": [0.30], "tolerance_m": 0.03})
    views = _partition_views()
    # one face confirmed in place, the other 2 cm out: the wall becomes the 0.12 m standard, the confirmed face stays
    result = refine_plan(tmp_path, _with_partition(0.10), settings=replace(SETTINGS, standard_thickness=True), views=views,
                         rasters=_rasters(_with_partition(0.12), views), transform=IDENTITY)
    assert result.applied and result.walls["wall:W006"]["mode"] == "thickness"
    piece = result.wall_pieces[5]
    assert np.asarray(piece["face"])[0, 0] == pytest.approx(2.013, abs=1e-9)
    assert np.asarray(piece["face_b"])[0, 0] - np.asarray(piece["face"])[0, 0] == pytest.approx(0.12, abs=1e-9)
    assert piece["thickness"] == pytest.approx(0.12, abs=1e-9)
    # both faces 4 cm off in the same direction: rigid move, thickness kept
    result = refine_plan(tmp_path, _with_partition(0.10), settings=replace(SETTINGS, standard_thickness=True), views=views,
                         rasters=_rasters(_with_partition(0.10, -0.04), views), transform=IDENTITY)
    assert result.applied and result.walls["wall:W006"]["mode"] == "rigid"
    piece = result.wall_pieces[5]
    assert np.asarray(piece["face"])[0, 0] == pytest.approx(2.013 - 0.04, abs=0.015)
    assert np.asarray(piece["face_b"])[0, 0] - np.asarray(piece["face"])[0, 0] == pytest.approx(0.10, abs=1e-9)


def _window_points(plan: PlanInputs, count: int = 400) -> np.ndarray:
    """Window-class evidence over the plan window span (frames / glass in the wall)."""
    window = plan.openings[0]
    rng = np.random.default_rng(3)
    x = rng.uniform(WIN_L + 0.003, WIN_R - 0.003, count)
    y = rng.uniform(Y0 - T + 0.01, Y0 - 0.01, count)
    assert window.width == pytest.approx(WIN_R - WIN_L)
    return np.column_stack((x, y))


def test_photo_fit_does_not_lower_opening_coverage(tmp_path):
    truth = _plan()
    pieces = copy.deepcopy(truth.wall_pieces)
    for key in ("face", "face_b"):
        pieces[0][key][1][0] = WIN_L + 0.04  # the photos show the window 4 cm narrower on the left
    window = truth.openings[0]
    truth = replace(truth, wall_pieces=pieces, openings=[replace(window, center=(window.center[0] + 0.02, window.center[1]), width=window.width - 0.04)])
    views = []
    for index in range(10):
        centre = (0.71 + 2.63 * (index + 0.37) / 10, 2.43 + 0.31 * math.sin(1.3 * index + 0.2), 1.31 + 0.27 * math.cos(1.7 * index))
        target = (1.15 + 1.3 * ((index * 0.61 + 0.23) % 1.0), Y0, 1.33 + 0.31 * math.sin(index))
        views.append(_look_at(centre, target, index, f"s{index:03d}"))
    rasters = _rasters(truth, views)
    points = _window_points(_plan())

    def coverage(item: PlanInputs) -> float:
        return photo_fit.window_point_coverage(item.openings, points, 0.005)

    unguarded = refine_plan(tmp_path, _plan(), settings=SETTINGS, views=views, rasters=rasters, transform=IDENTITY)
    assert unguarded.applied and unguarded.opening_objects[0].width < window.width - 0.005  # the jamb would narrow the window
    assert coverage(replace(_plan(), openings=list(unguarded.opening_objects))) < coverage(_plan())
    plan = _plan()
    guarded = refine_plan(tmp_path, plan, settings=SETTINGS, views=views, rasters=rasters, transform=IDENTITY, opening_coverage=coverage)
    after = plan if not guarded.applied else replace(plan, openings=list(guarded.opening_objects))
    assert coverage(after) >= coverage(plan)
    assert guarded.report["opening_guard"]["before"] == pytest.approx(coverage(plan))
    assert "jamb:O001L" not in {key for key, row in guarded.report["elements"].items() if row["accepted"]}
    # switched off, the guard changes nothing
    off = refine_plan(tmp_path, _plan(), settings=replace(SETTINGS, opening_guard=False), views=views, rasters=rasters, transform=IDENTITY,
                      opening_coverage=coverage)
    assert off.applied and off.opening_objects[0].width == pytest.approx(unguarded.opening_objects[0].width)
