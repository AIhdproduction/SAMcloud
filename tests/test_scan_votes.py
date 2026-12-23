# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Votes on 2 cm cells: one vote per station, exact sums, zones and memory."""

import numpy as np
import pytest

from samcloud.scan.votes import (INDOOR, OUTDOOR, CellVotes, Cells, StationVote, assign_zones, cell_keys, find_keys,
                                 geometry_weight)


def _cells(xyz, station=None):
    key = cell_keys(xyz)
    _, first = np.unique(key, return_index=True)
    station = np.zeros(len(xyz), np.uint16) if station is None else np.asarray(station, np.uint16)
    return Cells(key[first], np.asarray(xyz, np.float32)[first], np.full(len(first), .02, np.float32), station[first])


def _station(rows, views, threshold=.4, weights=None):
    vote = StationVote(np.asarray(rows), 3, 0)
    for index, view in enumerate(views):
        view = np.asarray(view, np.float32)
        vote.add_view(np.arange(len(rows)), view, np.zeros((len(rows), 0), np.float32), threshold,
                      None if weights is None else np.asarray(weights[index], np.float32))
    return vote


def test_many_views_of_one_station_count_once():
    votes = CellVotes(2, 3, 0)
    votes.add_station(_station([0, 1], [[[.8, 0, 0], [0, 0, 0]]] * 20))
    votes.add_station(_station([0], [[[0, .9, 0]]]))
    best, mean = votes.winners(np.arange(2))
    assert best.tolist() == [1, -1] and votes.stations.tolist() == [2, 0]
    assert mean[0] == pytest.approx(.45, abs=.01)


def test_soft_votes_of_two_stations_add_up():
    # 0.5 + 0.5 for the second class beats 0.6 for the first and third class of one station each
    votes = CellVotes(1, 3, 0)
    votes.add_station(_station([0], [[[.6, .5, 0]]]))
    votes.add_station(_station([0], [[[0, .5, .6]]]))
    assert votes.winners(np.array([0]))[0].tolist() == [1]


def test_weak_answers_are_no_evidence_and_weights_do_not_hide_votes():
    votes = CellVotes(1, 3, 0)
    votes.add_station(_station([0], [[[.39, .1, 0]]]))
    assert votes.stations[0] == 0
    votes.add_station(_station([0], [[[.9, 0, 0]]], weights=[[.1]]))
    votes.add_station(_station([0], [[[0, .5, 0]]], weights=[[1.]]))
    best, mean = votes.winners(np.array([0]))
    assert best[0] == 1 and mean[0] == pytest.approx(.5 / 1.1, abs=.02)
    near, far = geometry_weight(np.array([1., 20.]), np.array([1., 1.]))
    assert near > far > 0


def test_order_of_stations_does_not_matter():
    rng = np.random.default_rng(1)
    parts = [_station(np.arange(50), [rng.random((50, 3))]) for _ in range(6)]
    totals = []
    for order in (range(6), reversed(range(6))):
        votes = CellVotes(50, 3, 0)
        for number in order:
            votes.add_station(parts[number])
        totals.append(votes.classes.copy())
    assert np.array_equal(*totals)


def test_keys_are_unique_across_blocks_and_contain_whole_import_cells():
    xyz = np.array([[-.001, 0, 0], [.001, 0, 0], [3.999, 0, 0], [4.001, 0, 0], [-4.001, 7.9, -12.3]], np.float32)
    keys = cell_keys(xyz)
    assert len(set(keys.tolist())) == 5
    grid = np.arange(-2000, 2000, dtype=np.float64) * .005
    edge = np.repeat(np.nextafter(grid.astype(np.float32), np.inf)[:, None], 3, axis=1)
    inner = np.floor(edge[:, 0].astype(np.float64) * 200).astype(int)
    assert all(len(set(cell_keys(edge[inner // 4 == value]).tolist())) == 1 for value in np.unique(inner // 4)[:50])
    order = np.sort(keys)
    assert (find_keys(order, keys) >= 0).all() and find_keys(order, np.array([5])).tolist() == [-1]
    with pytest.raises(ValueError):
        cell_keys(np.array([[20_000., 0, 0]]))


def _plane(x, y, z, step=.1):
    grid = np.stack(np.meshgrid(np.arange(*x, step), np.arange(*y, step)), -1).reshape(-1, 2) + .005
    return np.column_stack((grid, np.full(len(grid), z)))


def test_zones_keep_a_lawn_behind_a_window_outside_and_a_room_behind_it_inside():
    floor, ceiling = _plane((0, 6), (0, 6), 0.), _plane((0, 6), (0, 6), 2.5)
    lawn, shared = _plane((10, 14), (0, 6), 0.), _plane((8, 9), (0, 6), 0.)
    hidden = _plane((2, 4), (2, 4), 1.)  # a table only the outdoor station sees through the window
    driveway = _plane((16, 18), (0, 6), 0.)  # both see it, the station inside the open garage better
    parts = (floor, ceiling, lawn, shared, hidden, driveway)
    xyz = np.concatenate(parts)
    part = np.repeat(np.arange(6), [len(points) for points in parts])
    cells = _cells(xyz, np.isin(part, [3, 4]))
    part = part[np.unique(cell_keys(xyz), return_index=True)[1]]
    near = {INDOOR: np.isin(part, [0, 1, 2, 5]) * .3 + (part == 3) * .1,
            OUTDOOR: np.isin(part, [3, 4]) * .5 + (part == 5) * .1}
    zone = assign_zones(cells, near, np.array([INDOOR, OUTDOOR], np.uint8))
    for number, expected in enumerate((INDOOR, INDOOR, OUTDOOR, OUTDOOR, INDOOR, OUTDOOR)):
        assert (zone[part == number] == expected).mean() > .99, number


def test_memory_of_the_largest_scan_stays_within_the_limit():
    assert CellVotes.bytes_needed(75_000_000, 25, 45) < 12e9
    votes = CellVotes(1000, 25, 45)
    assert sum(getattr(votes, name).nbytes for name in vars(votes)) == CellVotes.bytes_needed(1000, 25, 45)
