# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Measured site walls (thickness only where the back is seen), terrain meeting the walls, fences over cloud gaps.

Synthetic data only (no project files)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay
from shapely.geometry import LineString, Polygon

from samcloud.drone import contracts as c
from samcloud.outdoor_model.site_walls import build_site_elements, fence_features, site_wall_features
from samcloud.outdoor_model.terrain import build_terrain_elements, site_wall_footprints

RNG = np.random.default_rng(21)


# ------------------------------------------------------------------------------------------------ fences

def _fence(x0: float, x1: float, *, y: float = 0.0, height: float = 1.2, ground=None, per_m: int = 150) -> np.ndarray:
    n = int((x1 - x0) * per_m)
    x = RNG.uniform(x0, x1, n)
    yy = y + RNG.normal(0, 0.01, n)
    base = ground(np.column_stack([x, yy])) if ground is not None else np.zeros(n)
    z = np.where(RNG.random(n) < 0.3, height, RNG.uniform(0, height, n))
    return np.column_stack([x, yy, base + z])


def _bumpy(xy):
    xy = np.asarray(xy, float).reshape(-1, 2)
    return 0.05 * xy[:, 0] + 0.3 * np.sin(xy[:, 0] / 2.0)


def _fences(parts, extra=(), extra_class=c.BUILDING, ground=_bumpy, **cfg):
    xyz = np.vstack([*parts, *extra])
    classes = np.concatenate([np.full(sum(len(p) for p in parts), c.FENCE), np.full(sum(len(e) for e in extra), extra_class)]).astype(np.uint16)
    config = c.load_drone_config()
    config["site"]["fence"].update({"terrain_radius_m": 0.0, **cfg})
    report: dict = {}
    feats = [f for f in fence_features(c.PointSet(xyz=xyz, classes=classes), ground, config=config, report=report) if f.status == "ok"]
    return feats, report


def test_collinear_gap_is_bridged_on_the_terrain_at_the_same_height():
    feats, report = _fences([_fence(0, 8, ground=_bumpy), _fence(14, 20, ground=_bumpy)])
    assert len(feats) == 1, report
    fence = feats[0]
    inside = (fence.axis[:, 0] > 9.0) & (fence.axis[:, 0] < 13.0)
    assert inside.sum() >= 3                                   # the bridged stretch has its own vertices ...
    ground = _bumpy(fence.axis[inside, :2])
    assert np.abs(fence.bottom_z[inside] - ground).max() < 0.05  # ... with the bottom on the terrain
    assert np.abs(fence.axis[inside, 2] - fence.bottom_z[inside] - 1.2).max() < 0.08  # and the same height above it


def test_collinear_gap_stays_open_when_a_building_stands_in_it():
    house = np.column_stack([RNG.uniform(9, 13, 3000), RNG.uniform(-0.5, 0.5, 3000), RNG.uniform(0.0, 5.0, 3000)])
    house[:, 2] += _bumpy(house[:, :2])
    feats, _ = _fences([_fence(0, 8, ground=_bumpy), _fence(14, 20, ground=_bumpy)], extra=(house,))
    assert len(feats) == 2


def test_collinear_gap_over_pavement_stays_open_even_when_the_fence_runs_along_a_sidewalk():
    flat = lambda xy: np.zeros(len(np.asarray(xy).reshape(-1, 2)))  # noqa: E731
    # The whole strip (under both fence pieces and in the 6 m gap) is sidewalk: a driveway / path crossing stays open.
    walk = np.column_stack([RNG.uniform(-1, 21, 8000), RNG.uniform(-1.0, 1.0, 8000), RNG.normal(0, 0.01, 8000)])
    feats, report = _fences([_fence(0, 8), _fence(14, 20)], extra=(walk,), extra_class=c.SIDEWALK, ground=flat)
    assert len(feats) == 2, report
    # Control: the same gap on grass is bridged by the alignment rule.
    grass = walk.copy()
    feats, report = _fences([_fence(0, 8), _fence(14, 20)], extra=(grass,), extra_class=c.GROUND, ground=flat)
    assert len(feats) == 1, report


def test_offset_or_too_long_gaps_stay_open():
    feats, _ = _fences([_fence(0, 8), _fence(14, 20, y=1.5)], ground=lambda xy: np.zeros(len(np.asarray(xy).reshape(-1, 2))))
    assert len(feats) == 2                                     # the ends do not point at each other
    feats, _ = _fences([_fence(0, 8), _fence(19, 25)], ground=lambda xy: np.zeros(len(np.asarray(xy).reshape(-1, 2))))
    assert len(feats) == 2                                     # 11 m > bridge_collinear_m (10 m)
    feats, _ = _fences([_fence(0, 8), _fence(14, 20)], ground=lambda xy: np.zeros(len(np.asarray(xy).reshape(-1, 2))), bridge_collinear_m=0.0)
    assert len(feats) == 2                                     # rule off: as before


# ------------------------------------------------------------------------------------------------ walls

def _two_faced_wall(thickness: float = 0.4, length: float = 10.0, height: float = 1.5, n: int = 6000) -> np.ndarray:
    """Points on both faces (no crown seen): the wall stands free, its back face is measured."""
    x = RNG.uniform(0, length, n)
    side = np.where(RNG.random(n) < 0.5, 0.0, thickness)
    return np.column_stack([x, side + RNG.normal(0, 0.01, n), RNG.uniform(0, height, n)])


def _retaining_wall(length: float = 10.0, height: float = 2.0, n: int = 5000) -> np.ndarray:
    """Points on the front face only (y = 0); the ground behind (y > 0) reaches the wall top."""
    x = RNG.uniform(0, length, n)
    return np.column_stack([x, RNG.normal(0, 0.01, n), RNG.uniform(0, height, n)])


def _step_ground(xy):
    xy = np.asarray(xy, float).reshape(-1, 2)
    return np.where(xy[:, 1] > 0.0, 2.0, 0.0)


def test_two_faced_wall_gets_its_measured_thickness_and_a_centred_axis():
    ps = c.PointSet(_two_faced_wall(), np.full(6000, c.SITE_WALL, dtype=np.uint16))
    (wall,) = site_wall_features(ps, lambda xy: np.zeros(len(np.asarray(xy).reshape(-1, 2))))
    assert wall.thickness_source == "measured"
    assert abs(wall.thickness - 0.4) < 0.04
    assert np.abs(wall.axis[:, 1] - 0.2).max() < 0.04


def test_wall_seen_from_one_side_is_only_its_view_face_behind_the_face():
    ps = c.PointSet(_retaining_wall(), np.full(5000, c.SITE_WALL, dtype=np.uint16))
    (wall,) = site_wall_features(ps, _step_ground)
    assert wall.thickness_source == "view_face"
    elements, qa = build_site_elements([wall], [])
    assert not qa
    element = elements[0]
    assert element.evidence["thickness_source"] == "view_face" and element.param_origin["thickness"] == "assumed"
    ring = np.asarray(element.params.footprint)
    assert ring[:, 1].min() > -0.02                           # never in front of the measured face ...
    assert ring[:, 1].max() < 0.08                            # ... and no invented thickness behind it
    assert wall.base_z < 0.1 and wall.top_z > 1.8             # foot on the low ground, top at the wall top
    from samcloud.bim.core.ifc.outdoor_props import site_wall_props
    pset, _quantities = site_wall_props(element, (0.0, 0.0, 0.0))
    assert pset["Dicke_gemessen"] is False and pset["Modell"].startswith("Ansicht")
    # DXF: the SAMCLOUD_ATTR data and the label say that the thickness is not measured (layer S-WALL stays)
    from samcloud.dxf.text_language import translate_text
    from samcloud.outdoor_model.attributes import dxf_attributes
    from samcloud.outdoor_model.labels import label_entities
    assert dxf_attributes(element)["Dicke_gemessen"] is False
    frame = c.LocalFrame(origin_lv95=(2_600_000.0, 1_200_000.0, 400.0))
    texts = [e["text"] for e in label_entities([element], frame, config={}).get("S-WALL-TEXT", [])]
    assert texts and all(t.startswith("Mauer (Ansicht)") or t.startswith("h=") for t in texts), texts
    assert translate_text(texts[0], "en").startswith("Wall (view face)") or texts[0].startswith("h=")


def test_wall_on_flat_ground_without_terrain_keeps_the_plain_spread():
    ps = c.PointSet(_two_faced_wall(0.3), np.full(6000, c.SITE_WALL, dtype=np.uint16))
    (wall,) = site_wall_features(ps, None)
    assert wall.thickness_source == "measured" and 0.28 < wall.thickness < 0.4  # cross spread about the traced axis


# ------------------------------------------------------------------------------------------------ terrain at walls

def _grid_tin(fn, size=(-4.0, 4.0), x=(0.0, 10.0), step=0.25) -> c.LabeledTin:
    gx, gy = np.meshgrid(np.arange(x[0], x[1] + 1e-9, step), np.arange(size[0], size[1] + 1e-9, step))
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    tri = Delaunay(xy).simplices.astype(np.int64)
    return c.LabeledTin(vertices=np.column_stack([xy, fn(xy)]), triangles=tri, labels=np.zeros(len(tri), dtype=np.uint8))


def _wall_element(y0: float, y1: float, base: float, top: float):
    from samcloud.bim.core.model import SiteWallElement, SiteWallParams

    ring = [(1.0, y0), (9.0, y0), (9.0, y1), (1.0, y1)]
    return SiteWallElement(id="site-wall-0", tag="0", name="Mauer",
                           params=SiteWallParams(axis=[(1.0, 0.5 * (y0 + y1)), (9.0, 0.5 * (y0 + y1))], footprint=ring,
                                                 thickness=y1 - y0, base_z=base, top_z=top))


def test_terrain_ends_at_the_wall_foot_and_continues_on_top():
    ramp = lambda xy: 2.0 / (1.0 + np.exp(-np.asarray(xy)[:, 1] / 0.4))  # a TIN ramp smeared across the wall
    tin = _grid_tin(ramp)
    wall = _wall_element(0.0, 0.05, 0.0, 2.0)
    (terrain,), _ = build_terrain_elements(tin, config={}, site_walls=[wall])
    v = np.asarray(terrain.params.vertices)
    t = np.asarray(terrain.params.triangles)
    centres = v[t].mean(axis=1)
    footprint = site_wall_footprints([wall])[0]
    from shapely import contains_xy
    assert not contains_xy(footprint.buffer(-1e-4), centres[:, 0], centres[:, 1]).any()  # nothing through the wall
    beside = (v[:, 0] > 2.0) & (v[:, 0] < 8.0)
    front = beside & (v[:, 1] < 0.0) & (v[:, 1] > -0.3)
    behind = beside & (v[:, 1] > 0.05) & (v[:, 1] < 0.35)
    assert np.abs(v[front, 2]).max() < 0.35                    # low side: down to the wall foot (the ramp was ~1 m there)
    assert v[behind, 2].min() > 1.75                          # high side: up at the ground level behind the wall
    far = beside & (np.abs(v[:, 1]) > 2.0)
    assert np.allclose(v[far, 2], ramp(v[far, :2]))          # beyond the band the terrain is unchanged
    assert terrain.evidence["site_wall_settle"]["walls"] == 1


def test_terrain_beside_a_wall_on_flat_ground_stays_as_it_is():
    flat = lambda xy: np.full(len(np.asarray(xy)), 1.0)
    tin = _grid_tin(flat)
    (terrain,), _ = build_terrain_elements(tin, config={}, site_walls=[_wall_element(-0.15, 0.15, 1.0, 2.2)])
    v = np.asarray(terrain.params.vertices)
    assert np.allclose(v[:, 2], 1.0)
    without, _ = build_terrain_elements(tin, config={})
    assert len(np.asarray(without[0].params.triangles)) > 0  # no wall: the plain TIN (behaviour as before)


# ------------------------------------------------------------------------------------------------ roof planes

def test_large_roof_keeps_more_than_twelve_planes():
    from samcloud.buildings.roof_planes import detect_raster_roof_planes

    g = np.arange(0.0, 3.0, 0.2)
    gx, gy = np.meshgrid(g, g)
    cells = []
    for k in range(16):  # 16 roof parts of 9 m2 at different heights and pitches (a large, broken-up roof)
        x0, y0 = (k % 4) * 4.0, (k // 4) * 4.0
        z = 10.0 + [3.1, 0.4, 5.7, 2.2, 7.9, 1.3, 6.4, 4.8, 0.9, 8.6, 3.7, 5.2, 2.9, 7.1, 6.0, 4.1][k] + np.tan(np.radians(8 * (k % 6))) * gx.ravel() \
            * (1 if k % 2 else -1) + np.tan(np.radians(10 * (k % 4))) * gy.ravel()
        cells.append(np.column_stack([gx.ravel() + x0, gy.ravel() + y0, z]))
    xyz = np.vstack(cells)
    many = detect_raster_roof_planes(xyz, cell_area_m2=0.04, max_planes=40)
    capped = detect_raster_roof_planes(xyz, cell_area_m2=0.04, max_planes=12)
    assert len(many) >= 15 and len(capped) == 12  # two flat parts 0.2 m apart may merge


def test_ground_points_behind_the_wall_decide_even_when_the_terrain_model_lost_the_terrace():
    face = _retaining_wall()
    n = 4000
    behind = np.column_stack([RNG.uniform(0, 10, n), RNG.uniform(0.1, 3.0, n), np.full(n, 2.0) + RNG.normal(0, 0.01, n)])
    front = np.column_stack([RNG.uniform(0, 10, n), RNG.uniform(-3.0, -0.1, n), RNG.normal(0, 0.01, n)])
    ps = c.PointSet(np.vstack([face, behind, front]), np.concatenate([np.full(len(face), c.SITE_WALL), np.full(2 * n, c.GROUND)]).astype(np.uint16))
    (wall,) = site_wall_features(ps, lambda xy: np.zeros(len(np.asarray(xy).reshape(-1, 2))))  # the TIN is flat: terrace smoothed away
    assert wall.thickness_source == "view_face"
    elements, _ = build_site_elements([wall], [])
    left, right = elements[0].evidence["ground_left_z"], elements[0].evidence["ground_right_z"]
    high = left if np.asarray(elements[0].params.axis)[-1, 0] > np.asarray(elements[0].params.axis)[0, 0] else right
    assert min(v for v in high if v is not None) > 1.9        # the measured ground behind the wall is kept for the terrain


def test_terrain_beside_the_wall_follows_the_measured_ground_where_the_model_is_too_low():
    tin = _grid_tin(lambda xy: np.zeros(len(np.asarray(xy))))
    wall = _wall_element(0.0, 0.05, 0.0, 2.0)
    wall.evidence["ground_left_z"] = [2.0, 2.0]   # left of the axis direction (+x) is +y: the terrace measured by the points
    wall.evidence["ground_right_z"] = [0.0, 0.0]
    (terrain,), _ = build_terrain_elements(tin, config={}, site_walls=[wall])
    v = np.asarray(terrain.params.vertices)
    beside = (v[:, 0] > 2.0) & (v[:, 0] < 8.0)
    assert v[beside & (v[:, 1] > 0.05) & (v[:, 1] < 0.3), 2].min() > 1.6
    assert np.abs(v[beside & (v[:, 1] < 0.0), 2]).max() < 1e-9


def test_flat_strip_at_the_wall_foot_does_not_move_the_view_face():
    face = _retaining_wall()
    strip = np.column_stack([RNG.uniform(0, 10, 3000), RNG.uniform(-1.2, 0.0, 3000), RNG.normal(0.02, 0.01, 3000)])  # ground labelled wall
    ps = c.PointSet(np.vstack([face, strip]), np.full(len(face) + len(strip), c.SITE_WALL, dtype=np.uint16))
    walls = site_wall_features(ps, _step_ground)
    wall = max([w for w in walls if w.top_z - w.base_z > 1.0], key=lambda w: LineString(w.axis).length)  # strip parts: low traces
    assert wall.thickness_source == "view_face" and LineString(wall.axis).length > 9.0
    ring = np.asarray(build_site_elements([wall], [])[0][0].params.footprint)
    assert ring[:, 1].min() > -0.05 and ring[:, 1].max() < 0.1   # on the measured face, not in the middle of the strip


def test_thin_view_wall_across_a_measured_terrace_does_not_lower_it():
    from samcloud.bim.core.model import SiteWallElement, SiteWallParams

    terrace = _grid_tin(lambda xy: np.full(len(np.asarray(xy)), 1.0))      # dense, flat ground 1 m above the wall foot
    ring = [(1.0, -1.0), (9.0, 0.9), (9.0, 0.95), (1.0, -0.95)]            # 5 cm view face running obliquely across it
    wall = SiteWallElement(id="site-wall-3", tag="3", name="Mauer",
                           params=SiteWallParams(axis=[(1.0, -0.975), (9.0, 0.925)], footprint=ring, thickness=0.05, base_z=0.0, top_z=3.0))
    kwargs = dict(config={}, site_walls=[wall], dtm=np.ones((32, 40)), validity=np.ones((32, 40)), resolution=0.25)
    # asymmetric mask (north-up: row = floor((ymax - y) / res), col = floor((x - xmin) / res)): only the quadrant x < 5, y > 0
    mask = np.zeros((32, 40), bool)
    mask[:16, :20] = True
    (plain,), _ = build_terrain_elements(terrace, **kwargs)
    (kept,), _ = build_terrain_elements(terrace, measured_ground=mask, bounds=(0.0, -4.0, 10.0, 4.0), **kwargs)
    pv, kv = np.asarray(plain.params.vertices), np.asarray(kept.params.vertices)
    inside = lambda v: (v[:, 0] < 5.0 - 1e-9) & (v[:, 1] > 1e-9)
    assert pv[inside(pv), 2].min() < 0.5                                   # unprotected: settled down towards the wall foot
    assert np.abs(kv[inside(kv), 2] - 1.0).max() <= 0.05 + 1e-9            # inside the mask: kept
    assert kv[~inside(kv), 2].min() < 0.5                                  # outside the mask: still settled (a flipped / mirrored mask fails)
