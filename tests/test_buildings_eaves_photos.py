# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Round 5 D2 outdoor: eaves at the measured wall top (buildings.eaves) and facade-photo openings (openings.photo).

Synthetic fixtures: centimetre noise, coordinates off round values, nothing on grid / bin borders.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from shapely.geometry import Point, Polygon, box

from samcloud.buildings.eaves import eaves_settings, measure_eaves
from samcloud.buildings.extrude import roof_top_function
from samcloud.buildings.facade_photos import (
    FacadePhotoDetector, facade_point_frame, fuse_votes, label_regions, measured_columns, merge_photo_candidates, photo_settings,
)
from samcloud.buildings.overhang import ccw_ring, extrude_overhang, facade_inset_settings, facade_polygon, offset_ring, plane_roof_function
from samcloud.buildings.partition import Partition
from samcloud.drone.contracts import BUILDING, WINDOW, RoofPlane

OUTLINE = box(0.03, 0.07, 12.41, 8.29)        # roof outline incl. overhang
INSET = {"south": 0.27, "east": 0.0, "north": 0.0, "west": 0.0}  # facade behind the south roof edge


def _rng(seed=5):
    return np.random.default_rng(seed)


def _wall(rng, x0, y0, x1, y1, normal, z0, z1, density=1500):
    length = float(np.hypot(x1 - x0, y1 - y0))
    count = int(length * (z1 - z0) * density / 10)
    t = rng.uniform(0, 1, count)
    xyz = np.column_stack((x0 + t * (x1 - x0), y0 + t * (y1 - y0), rng.uniform(z0, z1, count)))
    xyz[:, :2] += np.asarray(normal)[None, :] * rng.normal(0, 0.012, count)[:, None]
    normals = np.tile([normal[0], normal[1], 0.0], (count, 1)) + rng.normal(0, 0.04, (count, 3))
    return xyz, normals


def _flat(z=6.0):
    plane = RoofPlane(np.array([0.0, 0.0, 1.0]), -z, np.arange(10), 0.01)
    return Partition([OUTLINE], []), np.array([1]), [plane]


def _heights(labels, planes):
    def heights(cell, xy):
        plane = planes[int(labels[cell]) - 1]
        return -(xy @ np.asarray(plane.normal[:2]) + plane.d) / plane.normal[2]
    return heights


def _scene(south_top: float, other_top: float = 5.97, parapet_dsm: float | None = None, seed=5):
    """Facade points (south facade INSET behind the roof edge, reaching ``south_top``) and a DSM of the flat 6 m roof."""
    rng = _rng(seed)
    x0, y0, x1, y1 = OUTLINE.bounds
    sy0 = y0 + INSET["south"]
    walls = [_wall(rng, x0 + 0.02, sy0, x1 - 0.02, sy0, (0, -1), 0.6, south_top), _wall(rng, x1, y0, x1, y1, (1, 0), 0.6, other_top),
             _wall(rng, x1, y1, x0, y1, (0, 1), 0.6, other_top), _wall(rng, x0, y1, x0, y0, (-1, 0), 0.6, other_top)]
    xyz = np.vstack([w[0] for w in walls])
    normals = np.vstack([w[1] for w in walls])
    classes = np.full(len(xyz), BUILDING)
    xs, ys = np.meshgrid(np.arange(x0 + 0.037, x1, 0.1), np.arange(y0 + 0.041, y1, 0.1))
    dsm = np.column_stack((xs.ravel(), ys.ravel(), np.full(xs.size, 6.0) + rng.normal(0, 0.01, xs.size)))
    if parapet_dsm is not None:  # parapet: 0.27 m overhang strip + 0.32 m behind the south facade at the wall top
        dsm[dsm[:, 1] < sy0 + 0.32, 2] = parapet_dsm + rng.normal(0, 0.01, int((dsm[:, 1] < sy0 + 0.32).sum()))
    return xyz, normals, classes, dsm


def _facade(xyz, normals, classes, partition, labels, planes):
    from samcloud.buildings.overhang import measure_facade_offsets

    settings = facade_inset_settings({"enabled": True})
    offsets, _ = measure_facade_offsets(ccw_ring(OUTLINE), xyz, normals, classes, ground_fn=lambda xy: np.zeros(len(xy)),
                                        roof_fn=plane_roof_function(partition.cells, _heights(labels, planes)), settings=settings)
    facade, strips, _reason, used = facade_polygon(OUTLINE, offsets, settings)
    return facade, strips, used


def _south_wall_top(vertices, faces, roles):
    """Highest vertex of the wall faces lying in the south facade plane."""
    y = OUTLINE.bounds[1] + INSET["south"]
    tops = [vertices[tri, 2].max() for tri in faces[roles == 1] if np.all(np.abs(vertices[tri, 1] - y) < 0.02)
            and abs(np.cross(vertices[tri[1]] - vertices[tri[0]], vertices[tri[2]] - vertices[tri[0]])[2]) < 1e-9]
    return max(tops)


def _south_edge(reports, ring):
    for report in reports:
        a, b = ring[report["edge"]], ring[(report["edge"] + 1) % len(ring)]
        if abs(a[1] - b[1]) < 1e-6 and a[1] < 1.0:
            return report
    raise AssertionError("no south edge")


def test_eaves_on_by_default_as_parapet_elements_and_extrusion_unchanged_without_bands():
    # (2026-12-06) the eave / parapet measurement is on by default; parapets are own elements (parapet_mode element),
    # so the roof mesh stays at the plane height and an empty band list changes nothing
    assert eaves_settings(None)["enabled"] is True and eaves_settings(None)["parapet_mode"] == "element"
    assert eaves_settings({"enabled": False})["enabled"] is False
    partition, labels, planes = _flat()
    xyz, normals, classes, _dsm = _scene(5.97)
    facade, strips, _used = _facade(xyz, normals, classes, partition, labels, planes)
    top = roof_top_function(partition, labels, planes, 0.0)
    plain = extrude_overhang(partition.cells, top, facade, strips, 0.0, thickness=0.2)
    empty = extrude_overhang(partition.cells, top, facade, strips, 0.0, thickness=0.2, raised=[])
    for a, b in zip(plain, empty):
        assert np.array_equal(a, b)


def test_parapet_above_the_fitted_roof_raises_the_south_roof_edge():
    partition, labels, planes = _flat()
    xyz, normals, classes, dsm = _scene(6.43, parapet_dsm=6.44)
    facade, strips, used = _facade(xyz, normals, classes, partition, labels, planes)
    ring = ccw_ring(OUTLINE)
    bands, reports = measure_eaves(ring, offset_ring(ring, used), xyz, normals, classes, roof_fn=plane_roof_function(partition.cells, _heights(labels, planes)),
                                   ground_fn=lambda xy: np.zeros(len(xy)), dsm_xyz=dsm, settings={"enabled": True})
    south = _south_edge(reports, ring)
    assert south["status"] == "raised" and south["wall_top_z"] == pytest.approx(6.43, abs=0.05)
    assert south["parapet_width_m"] == pytest.approx(0.3, abs=0.11)  # measured from the DSM (0.32 m behind the facade)
    assert all(r["status"] in ("roof edge fits", "short edge") for r in reports if r is not south)
    assert len(bands) == 1 and bands[0][1] == pytest.approx(6.43, abs=0.05)
    top = roof_top_function(partition, labels, planes, 0.0)
    vertices, faces, roles = extrude_overhang(partition.cells, top, facade, strips, 0.0, thickness=0.2, raised=bands)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert mesh.is_watertight and mesh.is_volume
    # roof edge and fascia over the south facade at the wall top, the rest of the roof at the plane
    south_y = OUTLINE.bounds[1]
    near_south = vertices[np.abs(vertices[:, 1] - south_y) < 1e-6]
    assert near_south[:, 2].max() == pytest.approx(bands[0][1], abs=1e-6)
    centre = vertices[(np.abs(vertices[:, 1] - 4.2) < 2.0) & (vertices[:, 2] > 3.0)]
    assert np.allclose(centre[:, 2], 6.0, atol=1e-6)
    # the south facade wall reaches the raised soffit (wall top - slab thickness)
    assert _south_wall_top(vertices, faces, roles) == pytest.approx(bands[0][1] - 0.2, abs=0.02)


def test_raise_needs_dsm_confirmation_and_ignores_small_or_huge_differences():
    partition, labels, planes = _flat()
    ring = ccw_ring(OUTLINE)
    roof_fn = plane_roof_function(partition.cells, _heights(labels, planes))
    for top, dsm_top, expected in ((6.43, None, "DSM does not confirm the edge"), (6.08, 6.08, "roof edge fits"), (8.2, 8.2, "wall top far above the roof edge")):
        xyz, normals, classes, dsm = _scene(top, parapet_dsm=dsm_top)
        _facade_poly, _strips, used = _facade(xyz, normals, classes, partition, labels, planes)
        bands, reports = measure_eaves(ring, offset_ring(ring, used), xyz, normals, classes, roof_fn=roof_fn, ground_fn=None, dsm_xyz=dsm,
                                       settings={"enabled": True})
        assert _south_edge(reports, ring)["status"] == expected and not bands


def test_wall_ending_deep_under_the_overhang_lowers_the_soffit():
    partition, labels, planes = _flat()
    xyz, normals, classes, dsm = _scene(5.47)  # south wall ends 0.53 m below the roof surface
    facade, strips, used = _facade(xyz, normals, classes, partition, labels, planes)
    ring = ccw_ring(OUTLINE)
    bands, reports = measure_eaves(ring, offset_ring(ring, used), xyz, normals, classes, roof_fn=plane_roof_function(partition.cells, _heights(labels, planes)),
                                   ground_fn=None, dsm_xyz=dsm, settings={"enabled": True}, soffit_thickness_m=0.2)
    assert _south_edge(reports, ring)["status"] == "deep fascia"
    assert len(bands) == 1 and bands[0][1] is None and bands[0][2] == pytest.approx(5.47, abs=0.05)
    top = roof_top_function(partition, labels, planes, 0.0)
    vertices, faces, roles = extrude_overhang(partition.cells, top, facade, strips, 0.0, thickness=0.2, raised=bands)
    assert trimesh.Trimesh(vertices, faces, process=False).is_watertight
    assert _south_wall_top(vertices, faces, roles) == pytest.approx(bands[0][2], abs=0.02)  # the facade ends at the measured wall top
    assert vertices[:, 2].max() == pytest.approx(6.0, abs=1e-6)  # roof surface unchanged


def test_gable_ends_are_not_eaves():
    x0, y0, x1, y1 = OUTLINE.bounds
    ym = 0.5 * (y0 + y1)
    slope = 0.5
    north = RoofPlane(np.array([0.0, slope, 1.0]) / np.linalg.norm([0.0, slope, 1.0]), 0.0, np.arange(10), 0.01)
    south = RoofPlane(np.array([0.0, -slope, 1.0]) / np.linalg.norm([0.0, -slope, 1.0]), 0.0, np.arange(10), 0.01)
    north.d = -float(north.normal[2] * 7.0 + north.normal[1] * ym)
    south.d = -float(south.normal[2] * 7.0 + south.normal[1] * ym)
    partition = Partition([box(x0, y0, x1, ym), box(x0, ym, x1, y1)], [(0, 1, x1 - x0)])
    labels, planes = np.array([2, 1]), [north, south]
    xyz, normals, classes, dsm = _scene(5.0)
    ring = ccw_ring(OUTLINE)
    _bands, reports = measure_eaves(ring, ring.copy(), xyz, normals, classes, roof_fn=plane_roof_function(partition.cells, _heights(labels, planes)),
                                    ground_fn=None, dsm_xyz=dsm, settings={"enabled": True})
    for report in reports:
        a, b = ring[report["edge"]], ring[(report["edge"] + 1) % len(ring)]
        if abs(a[0] - b[0]) < 1e-6:  # east / west: gable ends
            assert report["status"] == "sloped roof edge"


# ------------------------------------------------------------------------------------------------------ facade photos

class _Surface(SimpleNamespace):
    pass


def _surface(length=10.13, height=6.07):
    return _Surface(building_id=3, facade_index=0, origin_xy=np.array([0.0, 0.0]), direction_xy=np.array([1.0, 0.0]), normal_xy=np.array([0.0, -1.0]),
                    length=length, z_min=0.0, z_max=height, polygon=box(0.0, 0.0, length, height))


def test_votes_fuse_to_window_rectangles_and_noise_is_dropped():
    cell = 0.04
    grid = {"cell": cell, "z_max": 6.0}
    height, width = 150, 250
    votes = np.zeros((3, height, width), dtype=np.int32)
    seen = np.full((height, width), 4, dtype=np.int32)
    rows = slice(int((6.0 - 2.47) / cell), int((6.0 - 1.03) / cell))  # window z 1.03 .. 2.47
    cols = slice(int(2.13 / cell), int(4.41 / cell))                   # u 2.13 .. 4.41
    votes[0][rows, cols] = 3
    votes[0][10:20, 200:230] = 1  # one view only: noise
    labels, agreeing = fuse_votes(votes, seen, photo_settings({}))
    rects = label_regions(labels, grid, photo_settings({}), agreeing)
    assert len(rects) == 1
    rect = rects[0]
    assert rect["kind"] == "window" and rect["photo_views"] == 3
    assert rect["u0"] == pytest.approx(2.13, abs=0.05) and rect["u1"] == pytest.approx(4.41, abs=0.05)
    assert rect["z0"] == pytest.approx(1.03, abs=0.05) and rect["z1"] == pytest.approx(2.47, abs=0.05)


def _facade_cloud(band=(1.07, 8.93, 1.21, 2.63), pier=None, blank=None, seed=9):
    """Points of a 10 m facade (y = 0): wall points everywhere except the glass band (sparse window points, 0.12 m back)."""
    rng = _rng(seed)
    u, z = np.meshgrid(np.arange(0.017, 10.1, 0.035), np.arange(0.023, 6.0, 0.035))
    u, z = u.ravel() + rng.normal(0, 0.004, u.size), z.ravel() + rng.normal(0, 0.004, z.size)
    in_band = (u > band[0]) & (u < band[1]) & (z > band[2]) & (z < band[3])
    wall = ~in_band
    if pier is not None:
        wall |= in_band & (u > pier[0]) & (u < pier[1])
    glass = in_band & ~wall & (rng.uniform(size=u.size) < 0.05)
    xyz = np.vstack([np.column_stack((u[wall], rng.normal(0, 0.01, wall.sum()), z[wall])),
                     np.column_stack((u[glass], 0.12 + rng.normal(0, 0.01, glass.sum()), z[glass]))])
    classes = np.r_[np.full(wall.sum(), BUILDING), np.full(glass.sum(), WINDOW)]
    return xyz, classes


def _grid(u0, u1, z0=1.25, z1=2.6, points=40):
    return {"kind": "window", "u0": u0, "u1": u1, "z0": z0, "z1": z1, "points": points, "views": 5, "median_views": 5.0, "coverage": 0.8,
            "score": float(points), "inside": True, "source": "grid"}


def test_continuous_photo_band_stays_one_ribbon_and_splits_only_at_a_measured_pier():
    surface = _surface()
    photo = [{"kind": "window", "u0": 1.05, "u1": 8.95, "z0": 1.19, "z1": 2.65, "fill": 0.97, "photo_views": 3}]
    grid = [_grid(1.4, 2.1), _grid(4.3, 4.9), _grid(7.6, 8.4)]  # the point grid sees three separate glass patches
    xyz, classes = _facade_cloud()
    merged, rejected = merge_photo_candidates(grid, photo, facade_point_frame(xyz, classes, surface), photo_settings({}))
    assert len(merged) == 1 and not rejected
    assert merged[0]["source"] == "photo+grid" and merged[0]["u0"] == pytest.approx(1.05) and merged[0]["u1"] == pytest.approx(8.95)
    xyz, classes = _facade_cloud(pier=(4.97, 5.33))  # a measured 36 cm wall pier inside the band
    frame = facade_point_frame(xyz, classes, surface)
    assert len(measured_columns(frame, photo[0])) == 1
    merged, _ = merge_photo_candidates(grid, photo, frame, photo_settings({}))
    assert len(merged) == 2
    left, right = sorted(merged, key=lambda c: c["u0"])
    assert left["u1"] == pytest.approx(4.95, abs=0.11) and right["u0"] == pytest.approx(5.35, abs=0.11)


def test_one_grid_band_over_several_photo_windows_keeps_every_window():
    # the point grid sees one long glass band, the photos see three separate windows on it; all three must stay
    surface = _surface()
    photo = [{"kind": "window", "u0": u0, "u1": u0 + 1.4, "z0": 1.25, "z1": 2.6, "fill": 0.95, "photo_views": 3} for u0 in (1.0, 3.5, 6.0)]
    xyz, classes = _facade_cloud()
    merged, rejected = merge_photo_candidates([_grid(0.9, 7.5)], photo, facade_point_frame(xyz, classes, surface), photo_settings({}))
    assert not rejected
    assert sorted(round(m["u0"], 2) for m in merged) == [1.0, 3.5, 6.0] and all(m["source"] == "photo+grid" for m in merged)


def test_photo_window_on_blank_wall_is_rejected_but_kept_over_a_hole():
    surface = _surface()
    xyz, classes = _facade_cloud(band=(20.0, 21.0, 1.0, 2.0))  # no glass band at all: blank, well-measured wall
    frame = facade_point_frame(xyz, classes, surface)
    photo = [{"kind": "window", "u0": 3.03, "u1": 4.21, "z0": 1.13, "z1": 2.38, "fill": 0.9, "photo_views": 3}]
    merged, rejected = merge_photo_candidates([], photo, frame, photo_settings({}))
    assert not merged and "blank wall" in rejected[0][0]
    keep = xyz[:, 0] < 3.05
    keep |= xyz[:, 0] > 4.19
    keep |= (xyz[:, 2] < 1.15) | (xyz[:, 2] > 2.36)  # a hole in the wall points (glass gives no depth)
    merged, rejected = merge_photo_candidates([], photo, facade_point_frame(xyz[keep], classes[keep], surface), photo_settings({}))
    assert len(merged) == 1 and merged[0]["source"] == "photo"
    single = [dict(photo[0], photo_views=1)]
    merged, rejected = merge_photo_candidates([], single, facade_point_frame(xyz[keep], classes[keep], surface), photo_settings({}))
    assert not merged and "photo(s)" in rejected[0][0]


def test_grid_window_on_a_clearly_seen_blank_photo_area_is_vetoed():
    cell = 0.04
    seen = {"cell": cell, "z_max": 6.07, "seen": np.full((152, 254), 3, dtype=np.int32), "labelled": np.zeros((152, 254), dtype=np.uint8)}
    grid = [_grid(6.13, 6.97)]
    merged, rejected = merge_photo_candidates(grid, [], None, photo_settings({}), seen=seen)
    assert not merged and rejected[0][0] == "photos show a blank wall here"
    merged, _ = merge_photo_candidates(grid, [], None, photo_settings({"veto": False}), seen=seen)
    assert len(merged) == 1
    seen["seen"][:] = 1  # seen by one photo only: not enough to overrule the points
    merged, _ = merge_photo_candidates(grid, [], None, photo_settings({}), seen=seen)
    assert len(merged) == 1


def test_detector_rectifies_a_photo_and_finds_the_window(tmp_path):
    import cv2

    from samcloud.tools.class_audit.cameras import look_at

    surface = _surface()
    camera = look_at((5.07, -15.3, 3.1), (5.07, 0.0, 3.1), (0, 0, 1), 50.0, 800, 600, "flight/photo_1.jpg")
    # render the facade (y = 0): wall grey, a dark window u 2.17..4.33, z 1.11..2.52, sky outside the facade
    vv, uu = np.mgrid[0:600, 0:800]
    rays = np.stack(((uu + 0.5 - camera.cx) / camera.fx, (vv + 0.5 - camera.cy) / camera.fy, np.ones_like(uu, dtype=float)), axis=-1) @ camera.rotation
    t = -camera.center[1] / rays[..., 1]
    hit = camera.center[None, None, :] + rays * t[..., None]
    image = np.full((600, 800, 3), 250, dtype=np.uint8)
    on_facade = (hit[..., 0] >= 0) & (hit[..., 0] <= surface.length) & (hit[..., 2] >= 0) & (hit[..., 2] <= surface.z_max)
    image[on_facade] = 170
    window = on_facade & (hit[..., 0] > 2.17) & (hit[..., 0] < 4.33) & (hit[..., 2] > 1.11) & (hit[..., 2] < 2.52)
    image[window] = 25
    path = tmp_path / "photo_1.png"
    cv2.imwrite(str(path), image)

    class _Labeler:
        def label_image_scores(self, rgb):
            labels = (np.asarray(rgb)[..., 0] < 60).astype(np.uint8)
            return labels, labels.astype(np.float16)

    views = [SimpleNamespace(camera=camera, name=camera.name, image_path=path, depth_path=None)]
    detector = FacadePhotoDetector(tmp_path, None, {"enabled": True, "min_photo_views": 1}, labeler_factory=_Labeler, views=views,
                                   transform=lambda p: np.asarray(p, dtype=float))
    model = SimpleNamespace(vertices=np.array([[0.0, 0.0, 0.0], [10.13, 0.0, 0.0], [10.13, 0.0, 6.07], [0.0, 0.0, 6.07]]))
    found = detector.detect(model, [surface])
    detector.close()
    rects = found[0]["rects"]
    assert len(rects) == 1 and rects[0]["kind"] == "window"
    assert rects[0]["u0"] == pytest.approx(2.17, abs=0.08) and rects[0]["u1"] == pytest.approx(4.33, abs=0.08)
    assert rects[0]["z0"] == pytest.approx(1.11, abs=0.08) and rects[0]["z1"] == pytest.approx(2.52, abs=0.08)
    assert detector.report["labelled"] == 1
    # the second run reads the cached labels (no SAM call)
    again = FacadePhotoDetector(tmp_path, None, {"enabled": True, "min_photo_views": 1}, labeler_factory=lambda: None, views=views,
                                transform=lambda p: np.asarray(p, dtype=float))
    assert len(again.detect(model, [surface])[0]["rects"]) == 1 and again.report["cached"] == 1


def test_short_unmeasured_corner_jog_may_fold_when_the_long_facade_moves_in():
    # roof outline with a 0.35 x 0.3 m raster notch at the south-west corner; only the long west facade is measured (0.5 m inside)
    outline = Polygon([(0.35, 0.0), (10.07, 0.0), (10.07, 6.03), (0.0, 6.03), (0.0, 0.3), (0.35, 0.3)])
    ring = ccw_ring(outline)
    offsets = np.zeros((len(ring), 2))
    for index in range(len(ring)):
        a, b = ring[index], ring[(index + 1) % len(ring)]
        if abs(a[0]) < 1e-9 and abs(b[0]) < 1e-9:
            offsets[index] = (0.5, 0.5)
    off = facade_inset_settings({"enabled": True})
    assert off["fold_short_edges"] is False
    facade, _strips, reason, _used = facade_polygon(outline, offsets, off)
    assert facade is None and "flips" in reason
    on = facade_inset_settings({"enabled": True, "fold_short_edges": True})
    facade, strips, reason, used = facade_polygon(outline, offsets, on)
    assert facade is not None and facade.is_valid and reason == ""
    assert facade.area == pytest.approx(outline.area - 0.5 * (6.03 - 0.3), abs=0.06)
    partition, labels, planes = Partition([outline], []), np.array([1]), [RoofPlane(np.array([0.0, 0.0, 1.0]), -5.0, np.arange(10), 0.01)]
    top = roof_top_function(partition, labels, planes, 0.0)
    vertices, faces, _roles = extrude_overhang(partition.cells, top, facade, strips, 0.0, thickness=0.2)
    assert trimesh.Trimesh(vertices, faces, process=False).is_watertight


def test_cad_qa_counts_one_dxf_door_per_leaf_and_swing_arc():
    import ezdxf

    from samcloud.drone.qa_cad import _count_dxf

    doc = ezdxf.new()
    msp = doc.modelspace()
    for offset in (0.0, 5.3):  # two doors: leaf line + swing arc each
        msp.add_line((offset, 0.0), (offset + 1.1, 0.0), dxfattribs={"layer": "S-BLDG-DOOR"})
        msp.add_arc((offset, 0.0), 1.1, -90.0, 0.0, dxfattribs={"layer": "S-BLDG-DOOR"})
    assert _count_dxf(msp, "door") == 2


def test_detector_writes_no_cache_when_every_photo_fails(tmp_path):
    import cv2

    from samcloud.tools.class_audit.cameras import look_at

    surface = _surface()
    camera = look_at((5.07, -15.3, 3.1), (5.07, 0.0, 3.1), (0, 0, 1), 50.0, 800, 600, "flight/photo_1.jpg")
    path = tmp_path / "photo_1.png"
    cv2.imwrite(str(path), np.full((600, 800, 3), 170, dtype=np.uint8))

    class _FailingLabeler:
        def label_image_scores(self, rgb):
            raise FileNotFoundError("models/sam3.pt")

    views = [SimpleNamespace(camera=camera, name=camera.name, image_path=path, depth_path=None)]
    detector = FacadePhotoDetector(tmp_path, None, {"enabled": True, "min_photo_views": 1}, labeler_factory=_FailingLabeler, views=views,
                                   transform=lambda p: np.asarray(p, dtype=float))
    model = SimpleNamespace(vertices=np.array([[0.0, 0.0, 0.0], [10.13, 0.0, 0.0], [10.13, 0.0, 6.07], [0.0, 0.0, 6.07]]))
    found = detector.detect(model, [surface])
    detector.close()
    # every photo failed: no facade entry, the skip is reported and no all-zero votes/seen cache is written
    assert not found
    assert detector.report["skipped"].get("SAM3 failed on all photos") == 1
    assert not list((tmp_path / "processing_cache" / "facade_photos").glob("*.npz"))
