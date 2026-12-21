# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Glazed partitions: head rail + frame posts + glass at mid height become an interior wall (walls.glazed_partitions)."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import box

from samcloud.ortho.vector.double_walls import DoubleWallSettings, WallEvidence, WallRun, _Face, _glazed_partition_runs
from samcloud.ortho.vector.glazed_partitions import GlazedPartitionSettings, detect_glazed_partitions
from samcloud.ortho.vector.raster_grid import RasterGrid

PIXEL = 0.02
BINS = 16
HEIGHT = 2.47  # storey height, not a multiple of the bin or pixel size
GRID = RasterGrid(min_x=-0.013, max_y=6.017, pixel_size=PIXEL, width=520, height=310)


def _cells(x0: float, y0: float, x1: float, y1: float) -> tuple[slice, slice]:
    r0 = int((GRID.max_y - y1) / PIXEL)
    r1 = int((GRID.max_y - y0) / PIXEL) + 1
    c0 = int((x0 - GRID.min_x) / PIXEL)
    c1 = int((x1 - GRID.min_x) / PIXEL) + 1
    return slice(max(r0, 0), r1), slice(max(c0, 0), c1)


def _bins(low_m: float, high_m: float) -> np.uint32:
    value = 0
    for index in range(BINS):
        lo, hi = index * HEIGHT / BINS, (index + 1) * HEIGHT / BINS
        if hi > low_m and lo < high_m:
            value |= 1 << index
    return np.uint32(value)


def _scene(*, posts: bool = True, glass: bool = True, floor_both: bool = True, head_width: float = 0.05, rng_seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Two rooms (x 0-4.9 / 5.1-10) split at x = 5.003 by a head rail at 2.2-2.4 m from y 0.41 to 5.63."""
    rng = np.random.default_rng(rng_seed)
    bits = np.zeros((GRID.height, GRID.width), dtype=np.uint32)
    floor = np.zeros_like(bits, dtype=bool)
    floor[_cells(0.05, 0.05, 4.93 if floor_both else 0.0, 5.97)] = True
    floor[_cells(5.07, 0.05, 10.2, 5.97)] = True
    rail = _cells(5.003 - head_width / 2, 0.41, 5.003 + head_width / 2, 5.63)
    bits[rail] |= _bins(2.21, 2.40)
    bits[_cells(4.98, 0.41, 5.03, 5.63)] |= _bins(0.05, 0.12)  # floor channel
    if not glass:
        bits[rail] |= _bins(0.3, 2.2)
    if posts:
        for y in (1.517, 2.641, 3.703, 4.829):  # mullions / door frame, floor to rail
            bits[_cells(4.98, y - 0.03, 5.03, y + 0.03)] |= _bins(0.05, 2.40)
    # sparse noise (chairs, desks) away from the partition
    noise = rng.integers(0, bits.size, 400)
    bits.flat[noise] |= _bins(0.4, 0.9)
    return bits, floor


def test_glass_partition_with_posts_is_found() -> None:
    bits, floor = _scene()
    found, records = detect_glazed_partitions(bits, BINS, HEIGHT, floor, GRID, 1.0)
    assert len(found) == 1, records
    a, b = found[0]
    assert abs(a[0] - 5.0) < 0.08 and abs(b[0] - 5.0) < 0.08
    assert min(a[1], b[1]) < 0.7 and max(a[1], b[1]) > 5.3


def test_wall_existing_there_leaves_nothing_to_add() -> None:
    bits, floor = _scene()
    found, _ = detect_glazed_partitions(bits, BINS, HEIGHT, floor, GRID, 1.0, walls=box(4.9, 0.0, 5.1, 6.0))
    assert found == []


@pytest.mark.parametrize(
    ("scene", "why"),
    [
        ({"posts": False}, "beam over an open passage: no frame posts"),
        ({"glass": False}, "solid at mid height: a measured wall, not glass"),
        ({"floor_both": False}, "facade: floor on one side only"),
        ({"head_width": 0.9}, "soffit / lower ceiling: an area, not a thin line"),
    ],
)
def test_other_head_structures_are_no_glass_partition(scene: dict, why: str) -> None:
    bits, floor = _scene(**scene)
    found, records = detect_glazed_partitions(bits, BINS, HEIGHT, floor, GRID, 1.0)
    assert found == [], (why, records)


def test_pane_wider_than_the_limit_is_rejected() -> None:
    bits, floor = _scene()
    settings = GlazedPartitionSettings(max_pane_m=0.9)
    found, _ = detect_glazed_partitions(bits, BINS, HEIGHT, floor, GRID, 1.0, settings)
    assert found == []


def test_double_wall_stage_adds_a_thin_interior_run_only_when_enabled() -> None:
    bits, floor = _scene()
    evidence = WallEvidence(all_bits=bits, bins=BINS, storey_height=HEIGHT)
    # an existing wall across the bottom the partition runs into
    bottom = _Face(0, np.array([-0.013, 0.30]), np.array([10.2, 0.30]), {"type": "polyline"}, side=-1)
    faces = [bottom]
    runs = [WallRun(0, 0.0, bottom.length, 0.12, "exterior", "face")]
    settings = DoubleWallSettings(glazed_partitions=True)
    stats = _glazed_partition_runs(faces, runs, evidence, floor, GRID, 1.0, settings)
    assert stats["double_wall_glazed_partitions"] == 1
    added = runs[-1]
    assert (added.kind, added.evidence) == ("interior", "glazed-partition")
    assert added.thickness == pytest.approx(0.10)
    face = faces[added.face]
    assert face.entity["_source"] == "glazed_partition"
    centre_x = (face.start[0] + face.end[0]) / 2 + face.solid_normal[0] * added.thickness / 2
    assert abs(centre_x - 5.0) < 0.08
    assert min(face.start[1], face.end[1]) <= 0.31  # reaches into the bottom wall body
    assert DoubleWallSettings().glazed_partitions is False  # off by default


def test_room_divider_butting_into_the_glass_counts_as_a_frame_anchor() -> None:
    """A wall that ends at the partition splits it into two pieces with one post each: judged as one partition, both added."""
    bits, floor = _scene(posts=False)
    for y in (1.517, 4.829):
        bits[_cells(4.98, y - 0.03, 5.03, y + 0.03)] |= _bins(0.05, 2.40)
    divider = box(5.0, 2.953, 10.2, 3.147)
    found, records = detect_glazed_partitions(bits, BINS, HEIGHT, floor, GRID, 1.0, walls=divider)
    assert len(found) == 2, records
    spans = sorted((min(a[1], b[1]), max(a[1], b[1])) for a, b in found)
    assert spans[0][1] < 3.0 < spans[1][0]
    # without the divider (and still one post per half) the long pane fails the frame test
    found, _ = detect_glazed_partitions(bits, BINS, HEIGHT, floor, GRID, 1.0, GlazedPartitionSettings(max_pane_m=2.5))
    assert found == []


def _plan_with_partition():
    from openings3d_synth import make_plan
    from samcloud.bim.plan_model import PlanWall

    plan = make_plan(4.0)  # measured wall W001 along y = 0
    plan.walls.append(PlanWall(id="W002", centreline=[[4.3, 0.07], [8.1, 0.11]], thickness_m=0.10, kind="interior", evidence="glazed-partition"))
    return plan


def test_glazed_partition_is_scanned_on_its_own_line() -> None:
    from samcloud.bim.openings3d.config import load_openings_config
    from samcloud.bim.openings3d.walls import wall_lines

    lines = wall_lines(_plan_with_partition(), load_openings_config())
    ids = sorted(line.pieces for line in lines)
    assert ids == [("W001",), ("W002",)]  # collinear within merge_offset_m, but never merged with the measured wall


def test_refined_door_in_a_glazed_partition_snaps_to_its_pass1_line(tmp_path) -> None:
    from shapely.geometry import LineString

    from samcloud.bim.openings3d.apply import apply_refined_openings
    from samcloud.bim.openings3d.config import config_hash, load_openings_config
    from samcloud.bim.openings3d.model import OpeningsResult, RefinedOpening, save_openings_3d
    from samcloud.bim.openings3d.walls import walls_fingerprint, wall_lines
    from samcloud.bim.plan_model import save_plan_model

    plan = _plan_with_partition()
    config = load_openings_config()
    save_plan_model(plan, tmp_path)
    door = RefinedOpening(id="C001", kind="door", center=[6.21, 0.093], width_m=0.85, axis_angle=0.0105, wall_thickness_m=0.10, host_wall_id="W002",
                          sill_m=0.0, head_m=2.1, height_source="points", mullion_count=0, mullion_u=[], glazed=True, evidence="synthetic", confidence=0.7)
    save_openings_3d(OpeningsResult(openings=[door], inputs={"walls": walls_fingerprint(wall_lines(plan, config)), "config_hash": config_hash(config)}, mode="full"), tmp_path)
    faces = [LineString([(0.0, -0.125), (4.0, -0.125)])]  # only the measured wall has a face before the wall stage
    replaced, info = apply_refined_openings([], tmp_path, faces, 1.0)
    assert info["dropped"] == 0 and len(replaced) == 1
    assert replaced[0].kind == "DOOR" and abs(replaced[0].center[0] - 6.21) < 0.02
