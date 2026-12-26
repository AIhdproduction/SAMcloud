# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Behaviour tests for the non-GUI DXF export core."""

from __future__ import annotations

import time

import laspy
import numpy as np
import pytest

from dxf_synthetic import write_indoor_building
from samcloud.dxf.alignment import estimate_alignment
from samcloud.dxf.cancel import CancelToken, Cancelled
from samcloud.dxf.config import DxfExportConfig, PlausibilityConfig, load_dxf_config
from samcloud.dxf.las_source import Frame, plausibility_warnings, read_las_info
from samcloud.dxf.levels import assign_stairs, detect_levels
from samcloud.dxf.preview import create_preview
from samcloud.dxf.scale import two_point_scale


def test_chunked_reader_matches_full_las(tmp_path) -> None:
    path = write_indoor_building(tmp_path / "indoor.las")
    info = read_las_info(path, chunk_size=97)
    full = laspy.read(path)
    expected = {int(code): int(count) for code, count in zip(*np.unique(full.classification, return_counts=True))}
    assert info.point_count == len(full.points)
    assert info.class_histogram == expected


def test_lv95_local_coordinates_round_trip(tmp_path) -> None:
    path = write_indoor_building(tmp_path / "lv95.las", origin_offset=(2_600_000.0, 1_200_000.0, 500.0))
    info = read_las_info(path, chunk_size=101)
    original = np.array([[2_600_004.2, 1_200_003.4, 501.2]])
    local = info.frame.to_local(original)
    assert float(np.abs(local).max()) < 20.0
    assert np.allclose(info.frame.to_original(local), original, atol=0.001)


def test_preview_respects_limit_and_keeps_rgb_and_classes(tmp_path) -> None:
    path = write_indoor_building(tmp_path / "preview.las")
    info = read_las_info(path)
    preview = create_preview(path, info.frame, info=info, max_points=150, chunk_size=111)
    assert len(preview.xyz) <= 150
    assert preview.rgb is not None and preview.rgb.dtype == np.uint8
    assert preview.cls.dtype == np.uint8
    assert 102 in preview.cls
    source = laspy.read(path)
    source_rgb = np.column_stack((source.red, source.green, source.blue)).astype(np.uint16) // 257
    source_pairs = set(zip(np.asarray(source.classification, dtype=np.uint8), map(tuple, source_rgb), strict=True))
    preview_pairs = set(zip(preview.cls, map(tuple, preview.rgb), strict=True))
    assert preview_pairs <= source_pairs


def test_preview_downsamples_one_million_points_within_time_limit(tmp_path) -> None:
    path = tmp_path / "million-points.las"
    rng = np.random.default_rng(20261109)
    point_count = 1_000_000
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.scales = np.full(3, 0.001)
    cloud = laspy.LasData(header)
    cloud.xyz = rng.uniform(0.0, 100.0, (point_count, 3))
    cloud.classification = rng.integers(1, 120, point_count, dtype=np.uint8)
    cloud.red = rng.integers(0, 65536, point_count, dtype=np.uint16)
    cloud.green = rng.integers(0, 65536, point_count, dtype=np.uint16)
    cloud.blue = rng.integers(0, 65536, point_count, dtype=np.uint16)
    cloud.write(path)
    info = read_las_info(path, chunk_size=100_000)
    started = time.perf_counter()
    preview = create_preview(path, info.frame, info=info, max_points=10_000, chunk_size=100_000)
    assert time.perf_counter() - started < 10.0
    assert len(preview.xyz) <= 10_000


def test_plausibility_can_flag_scaled_building(tmp_path) -> None:
    normal = read_las_info(write_indoor_building(tmp_path / "normal.las"))
    scaled = read_las_info(write_indoor_building(tmp_path / "scaled.las", scale=0.37))
    config = DxfExportConfig(plausibility=PlausibilityConfig(indoor_min_extent=5.0, indoor_max_extent=500.0))
    assert not plausibility_warnings(normal, config)
    assert plausibility_warnings(scaled, config)


def test_two_point_scale_restores_metric_size() -> None:
    state = two_point_scale(np.array([0.0, 0.0, 0.0]), np.array([3.7, 0.0, 0.0]), 10.0)
    frame = Frame(np.zeros(3), state.factor)
    scaled_distance = np.linalg.norm(frame.to_local(np.array([[0.0, 0.0, 0.0], [3.7, 0.0, 0.0]]))[1])
    assert state.factor == pytest.approx(10.0 / 3.7)
    assert scaled_distance == pytest.approx(10.0, abs=0.01)


def test_gravity_alignment_corrects_three_degree_tilt(tmp_path) -> None:
    path = write_indoor_building(tmp_path / "tilted.las", tilt_degrees=3.0)
    cloud = laspy.read(path)
    xyz = np.column_stack((cloud.x, cloud.y, cloud.z))
    result = estimate_alignment(xyz, cloud.classification)
    corrected = xyz @ result.rotation.T
    floor = corrected[np.asarray(cloud.classification) == 102]
    _, _, vectors = np.linalg.svd(floor - floor.mean(axis=0), full_matrices=False)
    normal = vectors[-1]
    angle = np.degrees(np.arccos(np.clip(abs(normal[2]), -1.0, 1.0)))
    assert result.tilt_degrees == pytest.approx(3.0, abs=0.3)
    assert angle < 0.2


def test_level_detection_finds_two_storeys_and_names_them(tmp_path) -> None:
    path = write_indoor_building(tmp_path / "levels.las")
    cloud = laspy.read(path)
    xyz = np.column_stack((cloud.x, cloud.y, cloud.z))
    levels = detect_levels(xyz, cloud.classification)
    assert len(levels) == 2
    assert [level.name for level in levels] == ["1", "2"]
    assert [level.floor_z for level in levels] == pytest.approx([0.0, 3.0], abs=0.05)
    assert [level.ceiling_z for level in levels] == pytest.approx([2.6, 5.6], abs=0.05)
    floor_points = xyz[np.asarray(cloud.classification) == 102, 2]
    assert [level.point_count for level in levels] == [int(np.count_nonzero(np.abs(floor_points - level.floor_z) <= 0.05)) for level in levels]

    upper_floor = (np.asarray(cloud.classification) == 102) & (xyz[:, 2] > 1.5)
    extra_points = xyz[upper_floor][: int(np.count_nonzero(upper_floor) // 2)]
    extra_classes = np.full(len(extra_points), 102, dtype=np.uint8)
    upper_heavy_levels = detect_levels(np.vstack((xyz, extra_points)), np.concatenate((np.asarray(cloud.classification), extra_classes)))
    assert [level.name for level in upper_heavy_levels] == ["1", "2"]


def test_stairs_are_assigned_to_eg(tmp_path) -> None:
    path = write_indoor_building(tmp_path / "stairs.las")
    cloud = laspy.read(path)
    xyz = np.column_stack((cloud.x, cloud.y, cloud.z))
    levels = detect_levels(xyz, cloud.classification)
    stair_points = xyz[np.asarray(cloud.classification) == 105]
    levels_by_id = {level.id: level for level in levels}
    assigned_names = {levels_by_id[level_id].name for level_id in assign_stairs(levels, stair_points).values()}
    assert assigned_names == {"1"}


def test_level_fallback_without_floor_classes_is_flagged(tmp_path) -> None:
    path = write_indoor_building(tmp_path / "fallback.las")
    cloud = laspy.read(path)
    classes = np.asarray(cloud.classification).copy()
    classes[classes == 102] = 1
    levels = detect_levels(np.column_stack((cloud.x, cloud.y, cloud.z)), classes)
    assert levels
    assert all(level.low_confidence and level.reason for level in levels)


def test_cancelled_reader_and_preview_raise(tmp_path) -> None:
    path = write_indoor_building(tmp_path / "cancel.las")
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        read_las_info(path, cancel=token)
    with pytest.raises(Cancelled):
        create_preview(path, Frame(np.zeros(3)), cancel=token)


def test_config_defaults_and_validation(tmp_path) -> None:
    minimal = tmp_path / "minimal.yaml"
    minimal.write_text("mode_detection:\n  indoor_share: 0.2\n", encoding="utf-8")
    loaded = load_dxf_config(minimal)
    assert loaded.preview.max_points == 5_000_000
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("loading:\n  chunk_size: 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="chunk_size"):
        load_dxf_config(invalid)


def test_level_detection_rejects_the_stepped_office_ceiling() -> None:
    """Floor-labelled points 6 cm below the ceiling (reflections / mislabelled ceiling) formed a second storey; a floor peak
    within [ceiling - 0.5 m, ceiling + 0.1 m] of a lower storey's ceiling is dropped, a real upper floor (slab above) stays."""
    import dataclasses

    from samcloud.dxf.config import LevelsConfig
    from samcloud.dxf.levels import detect_levels

    rng = np.random.default_rng(20261127)

    def sheet(z: float, count: int) -> np.ndarray:
        return np.column_stack([rng.uniform(0.13, 7.91, count), rng.uniform(0.07, 5.93, count), rng.normal(z, 0.004, count)])

    floor, ceiling, fake = sheet(-0.053, 6000), sheet(2.408, 4000), sheet(2.347, 900)
    xyz = np.vstack([floor, ceiling, fake])
    cls = np.concatenate([np.full(len(floor), 102), np.full(len(ceiling), 101), np.full(len(fake), 102)]).astype(np.uint8)
    settings = LevelsConfig()
    levels = detect_levels(xyz, cls, config=settings)
    assert len(levels) == 1 and abs(levels[0].floor_z + 0.053) < 0.05 and abs(levels[0].ceiling_z - 2.408) < 0.05
    old = detect_levels(xyz, cls, config=dataclasses.replace(settings, fake_floor_below_ceiling_m=0.0, fake_floor_above_ceiling_m=0.0))
    assert [level.floor_z for level in old] == pytest.approx([-0.053, 2.347], abs=0.025)
    assert old[1].ceiling_z is None
    upper = sheet(2.713, 6000)  # a real upper floor 0.3 m above the lower ceiling
    xyz2 = np.vstack([floor, ceiling, upper, sheet(5.17, 4000)])
    cls2 = np.concatenate([np.full(len(floor), 102), np.full(len(ceiling), 101), np.full(len(upper), 102), np.full(4000, 101)]).astype(np.uint8)
    assert len(detect_levels(xyz2, cls2, config=settings)) == 2


@pytest.mark.parametrize("upper_floor", [2.497, 2.697], ids=["thin slab", "thick slab"])
def test_level_detection_keeps_two_real_storeys_with_a_stepped_lower_ceiling(upper_floor: float) -> None:
    # The landing has both a ceiling reflection and a separate upper floor above the slab.
    upper_ceiling = upper_floor + 2.211
    counts = [1500, 300, 1000, 1200, 1000]
    heights = np.repeat([-0.053, 2.347, 2.408, upper_floor, upper_ceiling], counts)
    xyz = np.column_stack((np.zeros_like(heights), np.zeros_like(heights), heights))
    classes = np.repeat([102, 102, 101, 102, 101], counts)
    levels = detect_levels(xyz, classes)
    assert [level.floor_z for level in levels] == pytest.approx([-0.053, upper_floor], abs=0.025)
    assert [level.ceiling_z for level in levels] == pytest.approx([2.408, upper_ceiling], abs=0.025)


def _tilted_stairwell(tilt_degrees: float) -> tuple[np.ndarray, np.ndarray]:
    """Three storeys of 3 m (0.3 m slabs) joined by dog-leg stairs with half landings (stairs class, soffit below).
    Like a real stairwell capture only the ground floor carries the floor class: the upper floors are unclassified (1)
    and stairs (105). The whole cloud is tilted by ``tilt_degrees`` about the x axis."""
    rng = np.random.default_rng(20261217)

    def sheet(x0: float, x1: float, y0: float, y1: float, z: float, count: int, code: int) -> tuple[np.ndarray, np.ndarray]:
        xyz = np.column_stack([rng.uniform(x0, x1, count), rng.uniform(y0, y1, count), rng.normal(z, 0.004, count)])
        return xyz, np.full(count, code, np.uint8)

    def wall(x0: float, y0: float, x1: float, y1: float, z0: float, z1: float, count: int) -> tuple[np.ndarray, np.ndarray]:
        t = rng.uniform(0, 1, count)
        xyz = np.column_stack([x0 + t * (x1 - x0), y0 + t * (y1 - y0), rng.uniform(z0, z1, count)])
        return xyz, np.full(count, 100, np.uint8)

    def flight(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> tuple[np.ndarray, np.ndarray]:
        steps = 9
        parts = [sheet(min(x0, x1) + abs(x1 - x0) * k / steps, min(x0, x1) + abs(x1 - x0) * (k + 1) / steps, y0, y1,
                       (z0 + (z1 - z0) * (k + 1) / steps) if x1 > x0 else (z0 + (z1 - z0) * (steps - k) / steps), 120, 105)
                 for k in range(steps)]
        return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    parts = []
    for storey, floor_class in enumerate((102, 1, 105)):
        base = 3.0 * storey
        parts += [sheet(0, 6, 0, 4, base, 5000, floor_class), sheet(0, 6, 0, 4, base + 2.7, 4000, 101)]
        parts += [wall(0, 0, 6, 0, base, base + 2.7, 1500), wall(0, 4, 6, 4, base, base + 2.7, 1500),
                  wall(0, 0, 0, 4, base, base + 2.7, 1000), wall(6, 0, 6, 4, base, base + 2.7, 1000)]
        if storey < 2:  # up along y = 1..2 to a half landing at +1.5 m (soffit 0.3 m below), back along y = 2..3
            parts += [flight(1.0, 4.0, 1.0, 2.0, base, base + 1.5), sheet(4.0, 5.0, 1.0, 3.0, base + 1.5, 700, 105),
                      sheet(4.0, 5.0, 1.0, 3.0, base + 1.2, 500, 101), flight(4.0, 1.0, 2.0, 3.0, base + 1.5, base + 3.0)]
    xyz = np.vstack([p[0] for p in parts])
    classes = np.concatenate([p[1] for p in parts])
    angle = np.radians(tilt_degrees)
    tilt = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(angle), -np.sin(angle)], [0.0, np.sin(angle), np.cos(angle)]])
    return xyz @ tilt.T, classes


def test_tilted_stairwell_gives_three_storeys_with_stairs_between() -> None:
    xyz, classes = _tilted_stairwell(10.0)
    alignment = estimate_alignment(xyz, classes)
    assert alignment.tilt_degrees == pytest.approx(10.0, abs=0.5)
    levelled = xyz @ alignment.rotation.T
    levels = detect_levels(levelled, classes)
    assert [level.name for level in levels] == ["1", "2", "3"]
    floors = np.array([level.floor_z for level in levels])
    assert floors - floors[0] == pytest.approx([0.0, 3.0, 6.0], abs=0.05)  # half landings at +1.5 m are no storeys
    assert [level.ceiling_z - level.floor_z for level in levels] == pytest.approx([2.7, 2.7, 2.7], abs=0.05)
    assert levels[0].reason is None and levels[1].reason and levels[2].reason  # upper floors inferred from their slab
    by_id = {level.id: level.name for level in levels}
    stairs = levelled[classes == 105]
    flights = stairs[stairs[:, 2] < floors[2] - 0.1]  # without the stairs-labelled top floor sheet
    assert {by_id[level_id] for level_id in assign_stairs(levels, flights).values()} == {"1", "2"}
    # without the slab rule the unclassified / stairs floors are lost: one storey
    from samcloud.dxf.config import LevelsConfig

    assert len(detect_levels(levelled, classes, config=LevelsConfig(slab_floor_classes=()))) == 1


def test_slab_floor_rule_leaves_a_single_room_with_furniture_alone() -> None:
    rng = np.random.default_rng(5)
    floor = np.column_stack([rng.uniform(0, 5, 4000), rng.uniform(0, 4, 4000), rng.normal(0.0, 0.004, 4000)])
    ceiling = floor + [0.0, 0.0, 2.5]
    table = np.column_stack([rng.uniform(1, 2, 600), rng.uniform(1, 2, 600), rng.normal(0.75, 0.004, 600)])
    clutter = np.column_stack([rng.uniform(0, 5, 800), rng.uniform(0, 4, 800), rng.normal(2.6, 0.004, 800)])  # above ceiling
    xyz = np.vstack([floor, ceiling, table, clutter])
    classes = np.repeat(np.array([102, 101, 1, 1], np.uint8), [4000, 4000, 600, 800])
    levels = detect_levels(xyz, classes)
    assert len(levels) == 1 and levels[0].reason is None


@pytest.mark.parametrize("loft_class", [1, 105])
def test_gallery_and_loft_bed_give_no_second_storey(loft_class: int) -> None:
    """A gallery in a 5 m high room (unclassified platform on a slab, ceiling below it) and a loft bed in a normal room
    are no storeys: the room ceiling also spans the open part of the room / lies less than a storey above the loft."""
    from samcloud.dxf.config import LevelsConfig

    rng = np.random.default_rng(11)

    def sheet(x1: float, z: float, count: int, code: int) -> tuple[np.ndarray, np.ndarray]:
        xyz = np.column_stack([rng.uniform(0, x1, count), rng.uniform(0, 4, count), rng.normal(z, 0.004, count)])
        return xyz, np.full(count, code, np.uint8)

    def cloud(*parts: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    # gallery over a third of a 6 x 4 m room: floor 0, gallery 2.6 (underside 2.35), roof 5.0 over the whole room
    gallery = cloud(sheet(6, 0.0, 5000, 102), sheet(2, 2.6, 3000, loft_class), sheet(2, 2.35, 1500, 101), sheet(6, 5.0, 4000, 101))
    assert len(detect_levels(*gallery)) == 1
    assert len(detect_levels(*gallery, config=LevelsConfig(slab_ceiling_overlap=0.0))) == 2  # the overlap rule decides
    # loft bed: platform 1.6 m (underside 1.35) in a 2.6 m room, no ceiling a storey above it
    loft = cloud(sheet(6, 0.0, 5000, 102), sheet(2, 1.6, 2000, loft_class), sheet(2, 1.35, 800, 101), sheet(6, 2.6, 4000, 101))
    assert len(detect_levels(*loft)) == 1


def _open_shaft_stairwell(stairs_to_top: bool, top_floor: float = 6.0, step_below_top: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """8 x 4 m stairwell, storeys every 3 m around an open 2 m shaft (x = 2..4) with the stairs in it (last riser just
    below the top landing). The upper floors are unclassified (1); the top storey is only a 1.5 m landing (x = 0..1.5,
    its underside at 5.7) under the roof at 8.7, which also covers the shaft and the rest of the plan (like a gallery
    under a high room ceiling). ``top_floor`` moves the top landing (storey 2 ceiling 0.3 m below it);
    ``step_below_top`` adds a weaker stairs-labelled step 0.17 m below the top landing (also on the slab)."""
    rng = np.random.default_rng(23)

    def sheet(x0: float, x1: float, z: float, count: int, code: int, y0: float = 0.0, y1: float = 4.0):
        xyz = np.column_stack([rng.uniform(x0, x1, count), rng.uniform(y0, y1, count), rng.normal(z, 0.004, count)])
        return xyz, np.full(count, code, np.uint8)

    parts = [sheet(0, 2, 0.0, 2500, 102), sheet(4, 8, 0.0, 4000, 102),       # ground floor around the shaft bottom
             sheet(2, 4, 0.0, 1500, 102),
             sheet(0, 2, 2.7, 2000, 101), sheet(4, 8, 2.7, 3000, 101),       # slab 1 underside, open over the shaft
             sheet(0, 2, 3.0, 2500, 1), sheet(4, 8, 3.0, 4000, 1),           # storey 2 floor (unclassified)
             sheet(0, 1.5, top_floor - 0.3, 1200, 101), sheet(0, 1.5, top_floor, 1500, 1),  # top landing and its underside
             sheet(0, 8, 8.7, 6000, 101)]                                    # roof over everything
    if step_below_top:
        parts.append(sheet(2.1, 3.9, top_floor - 0.17, 400, 105))
    top = int(round(top_floor * 6)) - 1 if stairs_to_top else 18
    for step in range(top):  # stairs in the shaft, 0.167 m risers
        half = (0.0, 2.0) if (step // 9) % 2 == 0 else (2.0, 4.0)
        parts.append(sheet(2.1, 3.9, (step + 1) / 6.0, 120, 105, *half))
    return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def test_top_storey_of_an_open_stairwell_continues_the_storey_sequence() -> None:
    xyz, classes = _open_shaft_stairwell(stairs_to_top=True)
    levels = detect_levels(xyz, classes)
    assert [level.floor_z for level in levels] == pytest.approx([0.0, 3.0, 6.0], abs=0.05)
    assert levels[2].ceiling_z == pytest.approx(8.7, abs=0.05)
    from samcloud.dxf.config import LevelsConfig

    # it also sits on the slab over the storey below (its ceiling 0.3 m under it): no regular sequence needed
    assert len(detect_levels(xyz, classes, config=LevelsConfig(storey_sequence_tolerance_m=-1.0))) == 3
    # the same landing without stairs up to it is a gallery: no storey
    xyz, classes = _open_shaft_stairwell(stairs_to_top=False)
    assert [level.floor_z for level in detect_levels(xyz, classes)] == pytest.approx([0.0, 3.0], abs=0.05)


def test_top_storey_of_an_irregular_stairwell_is_kept_at_its_landing() -> None:
    """Storey heights 3.0 m and 2.5 m (no regular sequence): the top landing under the open roof is still a storey, because
    stairs reach it and it sits on the slab over the ceiling of the storey below. A weaker stairs-labelled step just below
    the landing (also on that slab) loses to the landing."""
    xyz, classes = _open_shaft_stairwell(stairs_to_top=True, top_floor=5.5, step_below_top=True)
    levels = detect_levels(xyz, classes)
    assert [level.floor_z for level in levels] == pytest.approx([0.0, 3.0, 5.5], abs=0.05)
    assert levels[1].ceiling_z == pytest.approx(5.2, abs=0.05)
    xyz, classes = _open_shaft_stairwell(stairs_to_top=False, top_floor=5.5, step_below_top=True)
    assert len(detect_levels(xyz, classes)) == 2  # without stairs up to it the landing is a gallery


def _walled_storeys(upper_floor_class: int, extra: list[tuple[float, float, float, float, float, int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """6 x 4 m plan, ground floor (102) at 0 under a ceiling at 2.6, upper floor at 2.95 (``upper_floor_class``) under a
    ceiling at 5.5, wall points (100) along the perimeter at all heights; ``extra`` = (x0, x1, y0, y1, z, count, class)."""
    rng = np.random.default_rng(41)
    parts, codes = [], []

    def sheet(x0: float, x1: float, y0: float, y1: float, z: float, count: int, code: int) -> None:
        parts.append(np.column_stack([rng.uniform(x0, x1, count), rng.uniform(y0, y1, count), rng.normal(z, 0.004, count)]))
        codes.append(np.full(count, code, np.uint8))

    for x0, x1, y0, y1, z, count, code in [(0, 6, 0, 4, 0.0, 6000, 102), (0, 6, 0, 4, 2.6, 4000, 101),
                                            (0, 6, 0, 4, 2.95, 5000, upper_floor_class), (0, 6, 0, 4, 5.5, 4000, 101), *extra]:
        sheet(x0, x1, y0, y1, z, count, code)
    t = rng.uniform(0, 1, 20000)
    side = rng.integers(0, 4, 20000)
    x = np.where(side == 0, 6 * t, np.where(side == 1, 6.0, np.where(side == 2, 6 * t, 0.0)))
    y = np.where(side == 0, 0.0, np.where(side == 1, 4 * t, np.where(side == 2, 4.0, 4 * t)))
    parts.append(np.column_stack([x, y, rng.uniform(0.0, 5.5, 20000)]))
    codes.append(np.full(20000, 100, np.uint8))
    return np.vstack(parts), np.concatenate(codes)


def test_upper_floor_labelled_wall_is_found_from_its_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    """A storey floor labelled wall (a large horizontal surface on the slab over the ceiling below) is the storey floor,
    not the smaller stairs-labelled landing 0.35 m higher; without the large-surface rule the landing was taken."""
    landing = [(0, 1.5, 0, 1.0, 3.30, 600, 105)]
    levels = detect_levels(*_walled_storeys(100, landing))
    assert [level.floor_z for level in levels] == pytest.approx([0.0, 2.95], abs=0.03)
    assert levels[1].ceiling_z == pytest.approx(5.5, abs=0.03) and "slab" in (levels[1].reason or "")
    # the same building with an unclassified upper floor keeps its storeys
    assert [level.floor_z for level in detect_levels(*_walled_storeys(1, landing))] == pytest.approx([0.0, 2.95], abs=0.03)
    from samcloud.dxf import levels as levels_module

    monkeypatch.setattr(levels_module, "FLOOR_SURFACE_FOOTPRINT_SHARE", 99.0)  # large-surface rule off
    assert [level.floor_z for level in detect_levels(*_walled_storeys(100, landing))] == pytest.approx([0.0, 3.30], abs=0.03)


def test_large_table_and_shelf_tops_give_no_storey() -> None:
    """Furniture and shelf tops are no storeys even when they are large: they do not lie on a slab over a ceiling, or lie
    within a storey height of the floor below them."""
    tops = [(0.5, 5.5, 0.5, 3.5, 0.75, 4000, 117),   # a 15 m2 table top on the ground floor
            (0.5, 5.5, 0.5, 3.5, 2.30, 3000, 100),   # a shelf top labelled wall under the ceiling
            (0.5, 5.5, 0.5, 3.5, 3.70, 4000, 117)]   # a large table top on the upper storey
    levels = detect_levels(*_walled_storeys(100, tops))
    assert [level.floor_z for level in levels] == pytest.approx([0.0, 2.95], abs=0.03)


def test_a_storey_does_not_take_the_ceiling_of_the_storey_above():
    rng = np.random.default_rng(4)
    layers = [(0.0, 102), (2.6, 102), (4.9, 101)]  # the ceiling of the lower storey was never photographed
    xyz = np.vstack([np.column_stack((rng.uniform(0, 6, (20000, 2)), rng.normal(z, 0.01, 20000))) for z, _ in layers])
    levels = detect_levels(xyz, np.repeat([code for _, code in layers], 20000))
    assert [(round(level.floor_z, 1), round(level.ceiling_z, 1)) for level in levels] == [(0.0, 2.6), (2.6, 4.9)]


@pytest.mark.parametrize("floor, plate, ceiling", [
    ((0, 0, 10, 8), (0, 0, 10, 2), 5.2),  # gallery in a high hall
    ((0, 0, 10, 8), (0, 0, 2.5, 2.5), 5.2),  # landing of a stair
    ((0, 0, 10, 8), (0, 0, 7, 8), 2.6),  # storey with a void
    ((0, 0, 20, 8), (0, 0, 8, 8), 2.6),  # small upper storey: the high ceiling is only its own
])
def test_only_a_storey_floor_ends_the_room_below(floor, plate, ceiling):
    rng = np.random.default_rng(5)

    def layer(box, z):
        x0, y0, x1, y1 = box
        count = int(400 * (x1 - x0) * (y1 - y0))
        return np.column_stack((rng.uniform(x0, x1, count), rng.uniform(y0, y1, count), rng.normal(z, 0.01, count)))

    top = plate if floor[2] == 20 else floor
    layers = [(layer(floor, 0.0), 102), (layer(plate, 2.6), 102), (layer(top, 5.2), 101)]
    levels = detect_levels(np.vstack([points for points, _ in layers]), np.concatenate([np.full(len(points), code) for points, code in layers]))
    assert levels[0].ceiling_z == pytest.approx(ceiling, abs=0.05)
