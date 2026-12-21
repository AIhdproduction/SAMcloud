# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Roof forms from the building mesh (samcloud/buildings/roof_form.py) and the pipeline rules.

Synthetic buildings (16 x 10 m, eaves 6 m, 2 cm noise): flat with parapet, barrel, gable, hip, mono-pitch with a shed
dormer -> recognised form and parameters within tolerance; the form drives the roof of the reconstruction; check
``outdoor.roof_form_fit``; dormer roof faces; window spacing as the last step; the inner-rectangle switch."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon

from samcloud.buildings import roof_form as rf

L, W, EAVE = 16.0, 10.0, 6.0
FOOTPRINT = Polygon([(0, 0), (L, 0), (L, W), (0, W)])


def _walls(top, step=0.1):
    pts = []
    for (x0, y0), (x1, y1) in [((0, 0), (L, 0)), ((L, 0), (L, W)), ((L, W), (0, W)), ((0, W), (0, 0))]:
        for t in np.linspace(0, 1, int(math.hypot(x1 - x0, y1 - y0) / step)):
            x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            zs = np.arange(0.0, float(top(np.array([[x, y]]))[0]), step)
            pts.append(np.column_stack([np.full(len(zs), x), np.full(len(zs), y), zs]))
    return np.vstack(pts)


def synthetic(kind: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(roof points, wall points) of one synthetic building."""
    x, y = np.meshgrid(np.arange(0.05, L, 0.1), np.arange(0.05, W, 0.1), indexing="ij")
    xy = np.column_stack([x.ravel(), y.ravel()])
    pitch = math.radians(35)
    if kind == "flat":
        z = np.full(len(xy), EAVE)
        z[np.minimum.reduce([xy[:, 0], L - xy[:, 0], xy[:, 1], W - xy[:, 1]]) < 0.3] = EAVE + 0.8
        top = lambda p: np.full(len(p), EAVE + 0.8)  # noqa: E731
    elif kind == "gable":
        top = lambda p: EAVE + np.tan(pitch) * (W / 2 - np.abs(p[:, 1] - W / 2))  # noqa: E731
        z = top(xy)
    elif kind == "hip":
        top = lambda p: EAVE + np.tan(pitch) * np.minimum.reduce([p[:, 1], W - p[:, 1], p[:, 0], L - p[:, 0]])  # noqa: E731
        z = top(xy)
    elif kind == "mono":
        top = lambda p: EAVE + np.tan(math.radians(20)) * p[:, 1]  # noqa: E731
        z = top(xy)
        dormer = (xy[:, 0] > 6) & (xy[:, 0] < 10) & (xy[:, 1] > 2) & (xy[:, 1] < 6)  # shed dormer 4 m wide, 8 deg
        dz = EAVE + np.tan(math.radians(20)) * 6.0 + 0.05 - np.tan(math.radians(8)) * (6.0 - xy[:, 1])
        z[dormer] = np.maximum(z[dormer], dz[dormer])
    elif kind == "barrel":
        radius, zc = 7.0, EAVE + 2.0 - 7.0
        top = lambda p: zc + np.sqrt(np.maximum(radius ** 2 - (p[:, 1] - W / 2) ** 2, 0))  # noqa: E731
        z = top(xy)
    else:
        raise ValueError(kind)
    rng = np.random.default_rng(seed)
    roof = np.column_stack([xy, z]) + rng.normal(0, 0.02, (len(xy), 3))
    walls = _walls(top)
    walls = walls + rng.normal(0, 0.02, walls.shape)
    return roof, walls


@pytest.fixture(scope="module")
def meshes() -> dict:
    out = {}
    for kind in ("flat", "barrel", "gable", "hip", "mono"):
        roof, walls = synthetic(kind)
        out[kind] = (rf.building_mesh(np.vstack([roof, walls])), roof)
    return out


def _recognise(meshes, kind):
    mesh = meshes[kind][0]
    assert mesh is not None and len(mesh[1]) > 500
    return rf.recognize_roof(mesh[0], mesh[1], FOOTPRINT, 0.0)


def _axis_close(deg: float, target: float, tol: float = 3.0) -> bool:
    return abs((deg - target + 90.0) % 180.0 - 90.0) <= tol


def test_mesh_is_clean_and_hole_free_only_where_measured(meshes):
    vertices, faces = meshes["gable"][0]
    assert faces.shape[1] == 3 and len(faces) <= rf.DEFAULTS["max_triangles"]
    # no balloon below the building (nothing measured there) and nothing far outside the points
    assert vertices[:, 2].min() > -0.2
    assert vertices[:, 0].min() > -0.7 and vertices[:, 0].max() < L + 0.7


def test_flat_roof_with_parapet(meshes):
    r = _recognise(meshes, "flat")
    assert r["form"] == "flat" and r["confidence"] >= 0.6
    assert len(r["params"]["levels"]) == 1 and abs(r["params"]["levels"][0]["z"] - EAVE) < 0.05
    assert r["parapet"]["present"] and abs(r["parapet"]["height_m"] - 0.8) <= 0.15
    assert 0.1 <= r["parapet"]["thickness_m"] <= 0.6


def test_barrel_roof(meshes):
    r = _recognise(meshes, "barrel")
    assert r["form"] == "barrel" and r["confidence"] >= 0.6
    assert abs(r["params"]["radius_m"] - 7.0) <= 0.5
    assert _axis_close(r["params"]["axis_deg"], 0.0)
    assert abs(r["params"]["rise_m"] - 2.0) <= 0.3


def test_gable_roof(meshes):
    r = _recognise(meshes, "gable")
    assert r["form"] == "gable" and r["confidence"] >= 0.8
    assert all(abs(p - 35.0) <= 2.0 for p in r["params"]["pitch_deg"]) and r["params"]["symmetric"]
    assert _axis_close(r["params"]["ridge_deg"], 0.0) and r["params"]["ridge_parallel_to_axis"]
    assert abs(r["params"]["ridge_z"] - (EAVE + math.tan(math.radians(35)) * W / 2)) <= 0.25
    assert not r.get("dormers")


def test_hip_roof(meshes):
    r = _recognise(meshes, "hip")
    assert r["form"] == "hip" and r["confidence"] >= 0.8
    assert len(r["params"]["pitch_deg"]) == 4 and all(abs(p - 35.0) <= 2.0 for p in r["params"]["pitch_deg"])
    assert _axis_close(r["params"]["ridge_deg"], 0.0)


def test_mono_pitch_with_shed_dormer(meshes):
    r = _recognise(meshes, "mono")
    assert r["form"] == "mono_pitch" and r["confidence"] >= 0.8
    assert abs(r["params"]["pitch_deg"][0] - 20.0) <= 2.0
    dormers = r.get("dormers") or []
    assert len(dormers) == 1 and dormers[0]["type"] == "shed"
    assert abs(dormers[0]["width_m"] - 4.0) <= 0.6 and abs(dormers[0]["height_m"] - 0.94) <= 0.3
    assert abs(dormers[0]["pitch_deg"] - 8.0) <= 3.0


def test_gable_form_planes_are_idealised(meshes):
    r = _recognise(meshes, "gable")
    roof = meshes["gable"][1]
    from samcloud.drone.contracts import RoofPlane

    # measured planes slightly skewed (2 deg), as RANSAC leaves them
    measured = []
    for side in (1, -1):
        t = math.tan(math.radians(35))
        n = np.array([0.03, side * t, 1.0])
        n /= np.linalg.norm(n)
        z0 = EAVE + t * W / 2
        d = -float(n @ np.array([0.0, W / 2, z0]))
        inl = np.flatnonzero((roof[:, 1] > W / 2) if side == 1 else (roof[:, 1] <= W / 2))
        measured.append(RoofPlane(normal=n, d=d, inliers=inl, rmse=0.02, slope_deg=35.0))
    planes, info = rf.form_planes(r, roof, measured)
    assert info["form_planes"] == 2 and info["replaced_planes"] == 2
    a, b = (np.asarray(p.normal) for p in planes[:2])
    assert abs(a[0]) < 1e-6 and abs(b[0]) < 1e-6           # downhill exactly across the ridge: ridge parallel to x
    assert abs(abs(a[1]) - abs(b[1])) < 0.01                 # symmetric pitch
    assert all(abs(p.slope_deg - 35.0) <= 1.0 for p in planes[:2])


def test_roof_form_fit_of_a_matching_and_a_wrong_roof(meshes):
    mesh = meshes["gable"][0]
    t = math.tan(math.radians(35))
    v = np.array([[0, 0, EAVE], [L, 0, EAVE], [L, W / 2, EAVE + t * W / 2], [0, W / 2, EAVE + t * W / 2], [L, W, EAVE], [0, W, EAVE]], float)
    f = np.array([[0, 1, 2], [0, 2, 3], [3, 2, 4], [3, 4, 5]])
    good = rf.roof_form_fit(mesh, v, f, np.full(4, 2), 0.0)
    flat = v.copy()
    flat[:, 2] = EAVE
    bad = rf.roof_form_fit(mesh, flat, f, np.full(4, 2), 0.0)
    assert good["rmse_m"] < 0.15 and good["p90_m"] < 0.2
    assert bad["p90_m"] > 1.0


def _instance(kind):
    from samcloud.drone.contracts import BUILDING, ROOF_INCLINED, PointSet

    roof, walls = synthetic(kind, seed=1)
    xyz = np.vstack([roof, walls]) + np.array([100.0, 200.0, 0.0])
    classes = np.r_[np.full(len(roof), ROOF_INCLINED), np.full(len(walls), BUILDING)].astype(np.uint16)
    return PointSet(xyz, classes), roof + np.array([100.0, 200.0, 0.0])


@pytest.mark.parametrize("kind", ["gable"])
def test_reconstruction_uses_the_form_and_reports_it(kind):
    from samcloud.buildings.reconstruct import reconstruct_building
    from samcloud.drone.contracts import load_drone_config

    points, roof = _instance(kind)
    # 0.1 m DSM of the roof (highest point per cell)
    ij = np.floor(roof[:, :2] / 0.1).astype(int)
    _, first = np.unique(ij, axis=0, return_index=True)
    dsm = np.column_stack([(ij[first] + 0.5) * 0.1, roof[first, 2]])
    cfg = load_drone_config()
    model = reconstruct_building(points, 1, dtm_sampler=lambda *a: 0.0 if len(a) == 2 else np.zeros(len(np.asarray(a[0]).reshape(-1, 2))),
                                 config=cfg, dsm_roof_points=dsm, dsm_cell_area_m2=0.01, context_points=points)
    assert model.status == "ok", model.reason
    record = model.heights["roof_form"]
    assert record["form"] == "gable" and record["confidence"] >= 0.8
    assert record["roof_form_fit"]["p90_m"] is not None and record["roof_form_fit"]["p90_m"] < 0.25
    assert "applied" in record and "reason" in record
    off = {**cfg, "buildings": {**cfg["buildings"], "roof_form": {"enabled": False}}}
    plain = reconstruct_building(points, 1, dtm_sampler=lambda *a: 0.0 if len(a) == 2 else np.zeros(len(np.asarray(a[0]).reshape(-1, 2))),
                                 config=off, dsm_roof_points=dsm, dsm_cell_area_m2=0.01, context_points=points)
    assert plain.status == "ok" and "roof_form" not in plain.heights   # off = the existing route, unchanged


def test_low_confidence_keeps_the_existing_route():
    from samcloud.buildings.reconstruct import _form_candidate

    selected = ("p", "l", [], None, np.zeros((3, 3)), np.zeros((1, 3), int), np.array([2]), {"status": "ok"})
    mesh = (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), np.array([[0, 1, 2]]))
    built = []
    chosen, report = _form_candidate(selected, SimpleNamespace(xyz=np.zeros((0, 3))), [], FOOTPRINT, 0.0, mesh, rf.roof_form_settings(None),
                                     np.zeros((0, 3)), lambda planes: built.append(planes))
    assert chosen is selected and not report["applied"] and not built


def test_dormer_roof_faces_are_marked():
    from samcloud.outdoor_model.buildings import mark_dormer_slabs

    v = np.array([[0, 0, 5], [4, 0, 5], [4, 4, 5], [0, 4, 5], [10, 0, 5], [14, 0, 5], [14, 4, 5]], float)
    f = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]])
    slabs = [{"id": "a", "faces": [0, 1]}, {"id": "b", "faces": [2]}]
    marked = mark_dormer_slabs(slabs, v, f, [{"type": "shed", "outline": [[-0.1, -0.1], [4.1, -0.1], [4.1, 4.1], [-0.1, 4.1]]}])
    assert marked == 1 and slabs[0]["dormer"] == "shed" and "dormer" not in slabs[1]


def test_roof_form_fit_check():
    from samcloud.assistant.quality.common import Skip
    from samcloud.assistant.quality.outdoor_geometry import check_roof_form_fit

    def ctx(*records):
        buildings = [SimpleNamespace(id=f"building-{i}", evidence={"roof_form": r}) for i, r in enumerate(records)]
        return SimpleNamespace(of=lambda kind: buildings if kind == "building" else [])

    good = check_roof_form_fit(ctx({"form": "gable", "roof_form_fit": {"rmse_m": 0.05, "p90_m": 0.08}}))
    assert good.passed and good.score == pytest.approx(1.0)
    bad = check_roof_form_fit(ctx({"form": "flat", "roof_form_fit": {"rmse_m": 0.5, "p90_m": 0.9}}, {"form": "gable", "roof_form_fit": {"p90_m": 0.1, "rmse_m": 0.05}}))
    assert not bad.passed and bad.element_ids == ["building-0"] and 0.4 < bad.score < 0.6
    with pytest.raises(Skip):
        check_roof_form_fit(ctx({"form": "flat"}))


def test_window_spacing_with_interleaved_rows():
    from samcloud.buildings.facade_windows import space_windows

    # two rows with the same columns: sorted by u0 the row neighbours are not consecutive (earlier 51 pairs under 4 cm)
    items = [{"kind": "window", "u0": u0, "u1": u0 + 1.0, "z0": z0, "z1": z0 + 1.2} for z0 in (1.0, 4.0) for u0 in (0.0, 1.02, 2.04)]
    items.append({"kind": "door", "u0": 3.04, "u1": 4.0, "z0": 0.0, "z1": 2.1})
    moved = space_windows(items, 0.05)
    assert moved == 4
    for row in (1.0, 4.0):
        ws = sorted((w for w in items if w["kind"] == "window" and w["z0"] == row), key=lambda w: w["u0"])
        assert all(b["u0"] - a["u1"] >= 0.05 - 1e-9 for a, b in zip(ws, ws[1:]))
    assert items[-1]["u0"] == 3.04  # doors untouched


def test_inner_rectangle_switch_is_a_setting():
    from samcloud.buildings.outline_clean import outline_clean_settings

    assert outline_clean_settings(None)["square_roof_outline"] is True
    assert outline_clean_settings({"square_roof_outline": 0})["square_roof_outline"] is False


def test_window_spacing_on_the_host_wall_axis():
    from samcloud.drone.contracts import Evidence, Opening
    from samcloud.outdoor_model.buildings import _spaced_on_hosts

    def opening(facade, u0, u1, z0=3.7, kind="window"):
        return Opening(building_id=2, facade_index=facade, kind=kind, u0=u0, u1=u1, z0=z0, z1=z0 + 1.7, evidence=Evidence(), status="ok")

    # two facade surfaces on one host wall (index_map 0, 1 -> 0): the pairs 1 cm apart
    openings = [opening(0, 3.323, 4.779), opening(1, 4.794, 6.234), opening(1, 6.70, 7.77, z0=-0.85), opening(0, 9.0, 10.0, kind="door")]
    spaced = _spaced_on_hosts(openings, {0: 0, 1: 0})
    assert spaced[1].u0 - spaced[0].u1 == pytest.approx(0.05)
    assert spaced[2] is openings[2] and spaced[3] is openings[3]   # other row / door untouched
