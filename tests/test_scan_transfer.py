# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Classes from cells to points: thin parts, zones and distance limits."""

import numpy as np

from samcloud.scan.transfer import (CONTINUED, NEIGHBOUR, NONE, SUPPRESSED, VOTED, _as_uint16,
                                    _closest_per_cell, continue_surfaces, fill_cells, intensity_scale)
from samcloud.scan.votes import INDOOR, OUTDOOR, Cells, cell_keys


def _scene(xyz, klass, evidence, zone=None):
    key = cell_keys(np.asarray(xyz, np.float32))
    assert len(np.unique(key)) == len(key)
    order = np.argsort(key)
    cells = Cells(key[order], np.asarray(xyz, np.float32)[order], np.full(len(key), .01, np.float32),
                  np.zeros(len(key), np.uint16))
    zone = np.full(len(key), INDOOR) if zone is None else np.asarray(zone)
    result = {"zone": zone[order].astype(np.uint8), "class": np.asarray(klass, np.uint8)[order],
              "code": np.asarray(klass, np.uint8)[order] + 100, "confidence": np.full(len(key), 80, np.uint8),
              "evidence": np.asarray(evidence, np.uint8)[order], "fine_term": np.zeros(len(key), np.uint8),
              "seen": np.zeros(len(key), np.uint8), "flags": np.zeros(len(key), np.uint8),
              "instance_id": np.zeros(len(key), np.uint32)}
    return cells, result, np.argsort(order)


def test_thin_parts_keep_their_own_class():
    # a cable one cell wide in front of a wall, both voted
    line = np.arange(0, 1, .02) + .01
    wall = np.column_stack((line, np.full(50, .01), np.full(50, .01)))
    cable = wall + [0, .02, 0]
    cells, result, row = _scene(np.concatenate((wall, cable)), [2] * 50 + [13] * 50, [VOTED] * 100)
    fill_cells(cells, result, np.zeros((1, 3)))
    assert (result["class"][row[:50]] == 2).all() and (result["class"][row[50:]] == 13).all()


def test_reach_grows_with_the_scanner_distance_and_never_crosses_zones():
    xyz = [[.01, .01, .01], [.045, .01, .01],  # 3.5 cm away from the voted cell
           [.01, 1.01, .01], [.045, 1.01, .01]]
    klass, evidence = [2, 0, 2, 0], [VOTED, NONE, VOTED, NONE]
    for distance, expected in ((1., NONE), (9., NEIGHBOUR)):
        cells, result, row = _scene(xyz, klass, evidence, [INDOOR, INDOOR, OUTDOOR, INDOOR])
        fill_cells(cells, result, np.array([[0., 0., distance]]))
        assert result["evidence"][row].tolist() == [VOTED, expected, VOTED, NONE]
        assert result["class"][row[1]] == (2 if expected == NEIGHBOUR else 0) and result["class"][row[3]] == 0


def test_five_centimetres_are_the_limit_and_curtains_stay_unknown():
    xyz = [[.01, .01, .01], [.07, .01, .01], [.01, .035, .01]]
    cells, result, row = _scene(xyz, [2, 0, 0], [VOTED, NONE, SUPPRESSED])
    assert fill_cells(cells, result, np.array([[0., 0., 100.]])) == 0
    assert result["class"][row].tolist() == [2, 0, 0]


def test_neighbours_are_found_across_block_borders():
    cells, result, row = _scene([[3.99, -.01, 1.], [4.01, .01, 1.]], [2, 0], [VOTED, NONE])
    assert len(cells.starts) == 3
    fill_cells(cells, result, np.array([[0., 0., 20.]]))
    assert result["class"][row].tolist() == [2, 2]


def test_coarser_cloud_only_selects_measured_points():
    xyz = np.random.default_rng(2).uniform(-1, 1, (20_000, 3)).astype(np.float32)
    chosen = _closest_per_cell(xyz, .1)
    index = np.floor(xyz.astype(np.float64) / .1).astype(int)
    assert len(chosen) == len(np.unique(index, axis=0)) == len(np.unique(index[chosen], axis=0))


def test_an_unseen_floor_continues_but_nothing_else():
    line = np.arange(-3, 3, .02) + .01
    x, y = (axis.ravel() for axis in np.meshgrid(line, line))
    floor = np.column_stack((x, y, np.full(len(x), .01)))
    side = np.arange(0, .4, .02) + .01
    box = np.stack(np.meshgrid(side, side), axis=-1).reshape(-1, 2)
    box = np.column_stack((box, np.full(len(box), .31)))  # a lid 30 cm above the floor
    xyz = np.concatenate((floor, box))
    away = np.hypot(xyz[:, 0], xyz[:, 1])
    for radius, share in ((2., 1.), (2.9, .5)):  # an image without its lower part leaves a disc
        blind = away < radius
        cells, result, row = _scene(xyz, np.where(blind, 0, 4), np.where(blind, NONE, VOTED))
        weak = row[(away > .5) & (away < .6)]
        result["seen"][weak] = 1  # an image shows them, SAM3 gave no answer
        result["code"][result["class"] == 0] = 1
        count = continue_surfaces(cells, result, np.array([True]))
        lid, disc = row[len(floor):], np.setdiff1d(row[:len(floor)][blind[:len(floor)]], weak)
        assert (result["class"][lid] == 0).all() and (result["class"][weak] == 0).all()
        assert count == (result["evidence"] == CONTINUED).sum() > share * .95 * len(disc)
        assert (result["code"][result["evidence"] == CONTINUED] == 104).all()


def test_a_room_without_any_image_is_not_filled_from_the_next_one():
    line = np.arange(-2, 2, .02) + .01
    x, y = (axis.ravel() for axis in np.meshgrid(line, line))
    floor = np.column_stack((x, y, np.full(len(x), .01)))
    other = x > 0  # measured by a station without an image
    cells, result, row = _scene(floor, np.where(other, 0, 4), np.where(other, NONE, VOTED))
    cells.station[row] = other
    continue_surfaces(cells, result, np.array([True, False]))
    reached = result["class"][row] == 4
    assert reached[other & (x < .2)].all() and not reached[x > .4].any()


def test_a_mobile_scan_counts_the_distance_to_the_nearest_camera():
    for cameras, expected in (([[0., 0., 9.]], NEIGHBOUR), ([[0., 0., 9.], [0., 0., 1.]], NONE)):
        cells, result, row = _scene([[.01, .01, .01], [.045, .01, .01]], [2, 0], [VOTED, NONE])
        fill_cells(cells, result, np.array(cameras), mobile=True)
        assert result["evidence"][row[1]] == expected


def test_the_brightest_point_sets_the_intensity_scale():
    class Points:
        intensity = np.full(5_000_001, 10., np.float32)

        def chunks(self, size):
            return (slice(start, start + size) for start in range(0, len(self.intensity), size))

    points = Points()
    points.intensity[[7, 9]] = 3000., np.nan
    scale = intensity_scale(points)
    assert scale == (0., 3000.) and _as_uint16(np.array([0., 10., 3000.]), scale).tolist() == [0, 218, 65535]


def test_flagged_cells_fill_no_neighbour():
    cells, result, row = _scene([[.01, .01, 1.01], [.01, .03, 1.01]], [2, 0], [VOTED, NONE])
    result["flags"][row[0]] = 2
    assert fill_cells(cells, result, np.array([[0., 0., 100.]])) == 0
    assert result["class"][row].tolist() == [2, 0]
