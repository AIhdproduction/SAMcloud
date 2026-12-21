# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The LoD1 fallback of the buildings step stands on the roof points (absolute heights, roof levels)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon

from samcloud.drone import contracts as c
from samcloud.drone.run_environment import _building_lod1_fallback


def _points(cells):
    """Roof points (class 145) on 0.25 m grid cells: [(x0, y0, x1, y1, z)]; plus a few wall points (class 6) lower."""
    rows = []
    for x0, y0, x1, y1, z in cells:
        xs, ys = np.meshgrid(np.arange(x0 + 0.1, x1, 0.25), np.arange(y0 + 0.1, y1, 0.25))
        rows.append(np.column_stack((xs.ravel(), ys.ravel(), np.full(xs.size, z))))
    roof = np.vstack(rows)
    walls = np.column_stack((np.linspace(0, 20, 200), np.zeros(200), np.linspace(101, 108, 200)))
    xyz = np.vstack((roof, walls))
    classes = np.concatenate((np.full(len(roof), c.ROOF_FLAT), np.full(len(walls), 6)))
    return SimpleNamespace(xyz=xyz, classes=classes)


def _roof_z(model, x, y):
    v, f, r = np.asarray(model.vertices), np.asarray(model.faces), np.asarray(model.face_roles)
    best = None
    for tri in f[r == 2]:
        poly = Polygon(v[tri][:, :2])
        if poly.buffer(1e-6).contains(Polygon([(x, y), (x + 1e-3, y), (x, y + 1e-3)])):
            z = float(v[tri][:, 2].mean())
            best = z if best is None else max(best, z)
    return best


def test_flat_fallback_roof_is_the_absolute_median_of_its_roof_points():
    """The fallback passed the height above the ground as the absolute roof height (ground 100 m -> roof at 8 m)
    and took the 95th percentile of all points (a parapet / antenna top)."""
    inst = SimpleNamespace(footprint=Polygon([(0, 0), (20, 0), (20, 10), (0, 10)]))
    model = _building_lod1_fallback(inst, _points([(0, 0, 20, 10, 108.0)]), 6, lambda x, y: 100.0, "test")
    assert model.status == "lod1_fallback"
    assert float(np.max(np.asarray(model.vertices)[:, 2])) == pytest.approx(108.0, abs=0.01)
    assert float(np.min(np.asarray(model.vertices)[:, 2])) == pytest.approx(100.0, abs=0.01)


def test_fallback_with_two_roof_levels_builds_both_levels():
    inst = SimpleNamespace(footprint=Polygon([(0, 0), (20, 0), (20, 10), (0, 10)]))
    model = _building_lod1_fallback(inst, _points([(0, 0, 10, 10, 108.0), (10, 0, 20, 10, 111.0)]), 6, lambda x, y: 100.0, "test")
    assert model.heights.get("levels") == 2
    assert _roof_z(model, 4.0, 5.0) == pytest.approx(108.0, abs=0.05)
    assert _roof_z(model, 16.0, 5.0) == pytest.approx(111.0, abs=0.05)


# the partition cell ring of a drone test project building ("could not triangulate partition cell" -> LoD1 box): every vertex twice,
# a pinched spike at the start (relative coordinates, metres)
GCP_B6_RING = [[0.85, 0.25], [1.243, 0.0], [1.243, 0.0], [1.0, 0.0], [1.0, 0.0], [0.85, 0.25], [0.8, 0.3], [0.8, 0.3], [0.8, 0.6],
               [0.8, 0.6], [0.7, 0.6], [0.7, 0.6], [0.4, 1.0], [0.4, 1.0], [0.3, 1.0], [0.3, 1.0], [0.3, 1.3], [0.3, 1.3], [0.2, 1.3],
               [0.2, 1.3], [0.2, 1.6], [0.2, 1.6], [0.4, 1.7], [0.4, 1.7], [0.4, 1.9], [0.4, 1.9], [0.1, 2.1], [0.1, 2.1], [0.0, 2.3],
               [0.0, 2.3], [0.0, 2.8], [0.0, 2.8], [0.1, 2.8], [0.1, 2.8], [0.1, 2.873], [0.1, 2.873], [1.8, 1.8], [1.8, 1.8],
               [1.491, 1.295], [1.491, 1.295]]


def test_a_degenerate_partition_ring_is_triangulated_instead_of_failing_the_building():
    import shapely

    from samcloud.buildings.extrude import _triangulate_ring

    ring = [np.array((x + 116.0, y + 131.0)) for x, y in GCP_B6_RING]
    triangles = _triangulate_ring(ring)
    assert triangles
    xy = np.asarray(ring)
    covered = shapely.union_all([Polygon(xy[list(t)]) for t in triangles])
    expected = shapely.make_valid(Polygon(xy)).area
    assert covered.area == pytest.approx(expected, rel=1e-6)
    for a, b, cc in triangles:  # counter-clockwise like the ear clipping
        assert (xy[b, 0] - xy[a, 0]) * (xy[cc, 1] - xy[a, 1]) - (xy[b, 1] - xy[a, 1]) * (xy[cc, 0] - xy[a, 0]) > 0


def test_parallel_traces_of_one_wall_fall_back_to_the_roof_outline_not_a_sliver():
    """Three of four facade planes were parallel traces of its south wall; their corner
    intersections gave a 0.06 m2 sliver and the building fell back to a LoD1 box ("no usable footprint")."""
    from shapely.geometry import LineString

    from samcloud.buildings.footprint import footprint_from_facades
    from samcloud.drone.contracts import FacadePlane

    def plane(a, b):
        return FacadePlane(np.array((0.0, 1.0, 0.0)), 0.0, np.arange(0), 0.0, segment=LineString([a, b]))

    facades = [plane((0, 0.0), (11, 0.6)), plane((1, 0.15), (10, 0.65)), plane((0.5, 0.3), (11.2, 0.9)), plane((11, 0.6), (11.2, 5.4))]
    xs, ys = np.meshgrid(np.arange(0.1, 11, 0.25), np.arange(0.7, 5.5, 0.25))
    roof = np.column_stack((xs.ravel(), ys.ravel()))
    footprint, source = footprint_from_facades(facades, roof)
    assert source == "roof_outline"
    assert footprint.area > 40.0


def _wall_points(rect, step=0.1, z0=0.8, z1=5.0):
    (x0, y0), (x1, y1) = rect
    xs = list(np.arange(x0, x1, step))
    ys = list(np.arange(y0, y1, step))
    pts, normals = [], []
    for z in np.arange(z0, z1, 0.25):
        for x in xs:
            pts += [(x, y0, z), (x, y1, z)]; normals += [(0, -1, 0), (0, 1, 0)]
        for y in ys:
            pts += [(x0, y, z), (x1, y, z)]; normals += [(-1, 0, 0), (1, 0, 0)]
    return np.asarray(pts, float), np.asarray(normals, float)


def test_an_implausible_facade_arrangement_outline_gives_way_to_the_previous_method():
    from samcloud.buildings import reconstruct as RC

    settings = {"plausibility": {"min_area_m2": 10.0, "min_width_m": 2.5}}
    report = {}
    arranged = Polygon([(0, 0), (12, 0), (12, 8), (0, 8)])
    assert RC._choose_footprint(arranged, None, settings, report, None).equals(arranged)
    narrow = Polygon([(0, 0), (12, 0), (12, 2.4), (0, 2.4)])  # 2.4 m < 2.5 m: the previous outline keeps the building
    assert RC._choose_footprint(narrow, None, settings, report, None).is_empty and "implausible" in report["reason"]
    shed = Polygon([(0, 0), (3.2, 0), (3.2, 3.0), (0, 3.0)])  # 9.6 m2 < 10 m2 (gcp building-5)
    assert RC._choose_footprint(shed, None, settings, {}, None).is_empty


def test_the_model_with_the_better_facade_fit_is_kept(monkeypatch):
    """Both outline methods build the building; the facade-arrangement model only wins with a clearly better facade
    fit and no worse roof."""
    from types import SimpleNamespace

    from samcloud.buildings import reconstruct as RC

    def model(method, reason=""):
        return SimpleNamespace(status="ok", heights={"footprint": {"method": method, "reason": reason}}, tag=method)

    calls = []
    monkeypatch.setattr(RC, "_reconstruct_closed", lambda pts, bid, **kw: calls.append(kw["config"]["buildings"]["footprint"]["method"])
                        or model(kw["config"]["buildings"]["footprint"]["method"]))
    cfg = {"buildings": {"footprint": {"method": "facade_arrangement"}}}
    fits = {"facade_arrangement": {"facade": 0.80, "roof_p90_m": 0.10}, "facades": {"facade": 0.25, "roof_p90_m": 0.10}}
    monkeypatch.setattr(RC, "_model_fit", lambda m, ctx, pts, outline=None: fits[m.tag])
    monkeypatch.setattr("samcloud.buildings.canopies.roof_footprint", lambda *a: Polygon())
    assert RC._closed_best(None, 6, {"config": cfg}, None).tag == "facade_arrangement"
    assert calls == ["facade_arrangement", "facades"]
    fits["facade_arrangement"] = {"facade": 0.28, "roof_p90_m": 0.10}  # not clearly better: the previous model stays
    assert RC._closed_best(None, 6, {"config": cfg}, None).tag == "facades"
    fits["facade_arrangement"] = {"facade": 0.80, "roof_p90_m": 0.50}  # better walls, much worse roof: previous
    assert RC._closed_best(None, 6, {"config": cfg}, None).tag == "facades"


def test_an_arrangement_model_leaving_measured_roof_uncovered_is_not_chosen(monkeypatch):
    """Probe: the arrangement keeps the roof overhang outside the roof (roof holes 0.73 -> 0.42 on a drone test project)."""
    from types import SimpleNamespace

    from samcloud.buildings import reconstruct as RC

    monkeypatch.setattr(RC, "_reconstruct_closed", lambda pts, bid, **kw: SimpleNamespace(
        status="ok", heights={"footprint": {"method": kw["config"]["buildings"]["footprint"]["method"], "reason": ""}},
        tag=kw["config"]["buildings"]["footprint"]["method"], vertices=None, faces=None, face_roles=None))
    monkeypatch.setattr("samcloud.buildings.canopies.roof_footprint", lambda *a: Polygon())
    fits = {"facade_arrangement": {"facade": 0.9, "roof_p90_m": 0.1, "roof_missing": 0.20},
            "facades": {"facade": 0.4, "roof_p90_m": 0.1, "roof_missing": 0.02}}
    monkeypatch.setattr(RC, "_model_fit", lambda m, ctx, pts, outline=None: fits[m.tag])
    cfg = {"buildings": {"footprint": {"method": "facade_arrangement"}}}
    assert RC._closed_best(None, 6, {"config": cfg}, None).tag == "facades"


def test_a_failing_comparison_keeps_the_built_arrangement_model(monkeypatch):
    from types import SimpleNamespace

    from samcloud.buildings import reconstruct as RC

    built = SimpleNamespace(status="ok", heights={"footprint": {"method": "facade_arrangement", "reason": ""}})
    monkeypatch.setattr(RC, "_reconstruct_closed", lambda pts, bid, **kw: built if kw["config"]["buildings"]["footprint"]["method"] == "facade_arrangement"
                        else (_ for _ in ()).throw(ValueError("could not triangulate partition cell")))
    model = RC._closed_best(None, 6, {"config": {"buildings": {"footprint": {"method": "facade_arrangement"}}}}, None)
    assert model is built and "choice failed" in model.heights["footprint_choice"]["reason"]
