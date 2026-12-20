# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor round 5 (C2): short wall pieces without a wall of their own are peeled from their free end."""

from __future__ import annotations

import numpy as np
import pytest

from samcloud.ortho.vector import double_walls as dw
from samcloud.ortho.vector.raster_grid import RasterGrid

RNG = np.random.default_rng(11)
STOREY = 2.47


def _grid(x0: float = -1.03, y0: float = -1.97, x1: float = 5.01, y1: float = 3.03, pixel: float = 0.02) -> RasterGrid:
    return RasterGrid(min_x=x0, max_y=y1, pixel_size=pixel, width=int(round((x1 - x0) / pixel)), height=int(round((y1 - y0) / pixel)))


def _face(index: int, a: tuple[float, float], b: tuple[float, float], side: int = 1) -> dw._Face:
    face = dw._Face(index, np.asarray(a, float), np.asarray(b, float), {"type": "polyline", "points": [list(a), list(b)], "closed": False, "_source": "ceiling"})
    face.side = side
    return face


def _wall_bits(grid: RasterGrid, lines: list[tuple[tuple[float, float], tuple[float, float]]], bins: int = 16) -> np.ndarray:
    """Wall-class points over the full storey height along each line (noisy, not on pixel edges)."""
    bits = np.zeros((grid.height, grid.width), dtype=np.uint32)
    for a, b in lines:
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = RNG.uniform(0.0, 1.0, 4000)
        xy = a[None, :] + t[:, None] * (b - a)[None, :] + RNG.normal(0.0, 0.007, (4000, 2))
        for x, y in xy:
            row, col = grid.local_to_pixel(float(x), float(y)) if hasattr(grid, "local_to_pixel") else (int((grid.max_y - y) / grid.pixel_size), int((x - grid.min_x) / grid.pixel_size))
            row, col = int(row), int(col)
            if 0 <= row < grid.height and 0 <= col < grid.width:
                bits[row, col] = np.uint32((1 << bins) - 1)
    return bits


def _scene(stub_walls: bool, camera: tuple[float, float] | None = None):
    # long measured wall along y = 0.013 (body below), and an L chain of three 0.6 m pieces standing on it, free at its far end
    faces = [
        _face(0, (-0.51, 0.013), (4.47, 0.013), side=-1),
        _face(1, (1.507, 0.013), (1.511, 0.617)),
        _face(2, (1.511, 0.617), (2.113, 0.621)),
        _face(3, (2.113, 0.621), (2.117, 1.223)),
    ]
    runs = [dw.WallRun(face.index, 0.0, face.length, 0.17, "exterior", "exterior") for face in faces]
    grid = _grid()
    lines = [((-0.51, 0.013), (4.47, 0.013))]
    if stub_walls:
        lines += [((1.507, 0.013), (1.511, 0.617)), ((1.511, 0.617), (2.113, 0.621)), ((2.113, 0.621), (2.117, 1.223))]
    evidence = dw.WallEvidence(wall_bits=_wall_bits(grid, lines), bins=16, storey_height=STOREY,
                               cameras=None if camera is None else np.asarray([camera], float))
    return runs, faces, grid, evidence


def test_unsupported_chain_is_peeled_from_its_free_end_and_the_measured_wall_stays() -> None:
    runs, faces, grid, evidence = _scene(stub_walls=False)
    removed = dw._peel_unsupported_stubs(runs, faces, [], evidence, grid, 1.0, dw.DoubleWallSettings(stub_peel=True))
    assert len(removed) == 3
    assert [run.face for run in runs] == [0]


def test_pieces_with_their_own_wall_points_are_kept() -> None:
    runs, faces, grid, evidence = _scene(stub_walls=True)
    removed = dw._peel_unsupported_stubs(runs, faces, [], evidence, grid, 1.0, dw.DoubleWallSettings(stub_peel=True))
    assert removed == [] and len(runs) == 4


class _Opening:
    def __init__(self, kind: str, center: tuple[float, float], width: float, angle: float = 0.0, thickness: float = 0.17) -> None:
        self.kind, self.center, self.width, self.axis_angle, self.thickness = kind, center, width, angle, thickness


def test_a_piece_carrying_an_opening_is_kept_and_stops_the_peeling() -> None:
    runs, faces, grid, evidence = _scene(stub_walls=False)
    door = _Opening("DOOR", (1.78, 0.7), 0.1)
    removed = dw._peel_unsupported_stubs(runs, faces, [door], evidence, grid, 1.0, dw.DoubleWallSettings(stub_peel=True))
    # the free end piece goes; the piece with the door stays and so does the piece behind it
    assert len(removed) == 1
    assert sorted(run.face for run in runs) == [0, 1, 2]


def test_long_pieces_are_never_peeled() -> None:
    runs, faces, grid, evidence = _scene(stub_walls=False)
    removed = dw._peel_unsupported_stubs(runs, faces, [], evidence, grid, 1.0, dw.DoubleWallSettings(stub_peel=True, stub_peel_max_m=0.5))
    assert removed == [] and len(runs) == 4


def test_closed_piece_a_camera_walked_through_goes() -> None:
    # a single piece between two measured walls (no free end): kept, unless the walk passed through it
    faces = [_face(0, (-0.51, 0.013), (4.47, 0.013), side=-1), _face(1, (-0.51, 1.413), (4.47, 1.413)), _face(2, (2.003, 0.013), (2.007, 1.413))]
    runs = [dw.WallRun(face.index, 0.0, face.length, 0.17, "exterior", "exterior") for face in faces]
    grid = _grid()
    bits = _wall_bits(grid, [((-0.51, 0.013), (4.47, 0.013)), ((-0.51, 1.413), (4.47, 1.413))])
    settings = dw.DoubleWallSettings(stub_peel=True, stub_peel_max_m=1.5)
    kept = dw._peel_unsupported_stubs(list(runs), faces, [], dw.WallEvidence(wall_bits=bits, bins=16, storey_height=STOREY), grid, 1.0, settings)
    assert kept == []
    walked = list(runs)
    removed = dw._peel_unsupported_stubs(walked, faces, [], dw.WallEvidence(wall_bits=bits, bins=16, storey_height=STOREY, cameras=np.asarray([[1.93, 0.71]])), grid, 1.0, settings)
    assert len(removed) == 1 and sorted(run.face for run in walked) == [0, 1]


def test_switch_is_off_by_default() -> None:
    assert dw.DoubleWallSettings().stub_peel is False


# --------------------------------------------------------------------------------------------------------------------------
# kitchen run ends from the measured front
# --------------------------------------------------------------------------------------------------------------------------

from shapely.geometry import box  # noqa: E402

from samcloud.bim.plan_model import PlanFurniture  # noqa: E402
from samcloud.ortho.vector.plan_furniture_tidy import FurnitureTidySettings, tidy_plan_furniture  # noqa: E402


def _ring(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _unit(identifier: str, kind: str, rect: tuple[float, float, float, float], z0: float, z1: float) -> PlanFurniture:
    outline = _ring(*rect)
    return PlanFurniture(identifier, None, kind, kind, kind, "A-EINB", outline, z_min=z0, z_max=z1, z_source="points",
                         solids=[{"type": "extrusion", "role": "base", "part_source": "measured", "outline": outline, "z_min": z0, "z_max": z1}])


def _front(x0: float, x1: float, y: float, z0: float = 0.05, z1: float = 0.95, n: int = 3000) -> np.ndarray:
    return np.stack([RNG.uniform(x0, x1, n), y + RNG.normal(0.0, 0.006, n), RNG.uniform(z0, z1, n)], axis=1)


def _bar_scene():
    # free-standing counter drawn 0.013..1.987 along x, 0.023..0.687 deep; its measured fronts run on to x = 2.137
    base = _unit("F1", "kitchen_base", (0.013, 0.023, 1.987, 0.687), -0.02, 0.88)
    top = _unit("F2", "worktop", (0.013, 0.023, 1.987, 0.687), 0.88, 0.92)
    points = np.vstack([_front(0.013, 2.137, 0.021), _front(0.013, 2.137, 0.689)])
    return base, top, points


def test_kitchen_run_continues_to_the_end_of_its_measured_front() -> None:
    base, top, points = _bar_scene()
    settings = FurnitureTidySettings(kitchen_run_ends_enabled=True)
    items, report = tidy_plan_furniture([base, top], [], None, 0.0, 1.0, settings, kitchen_points=points)
    for item in items:
        xs = [p[0] for p in item.footprint]
        assert max(xs) == pytest.approx(2.137, abs=0.05) and min(xs) == pytest.approx(0.013, abs=1e-6)
        assert max(p[0] for solid in item.solids for p in solid["outline"]) == pytest.approx(max(xs), abs=1e-6)
    assert report["kitchen_run_ends"][0]["items"] == ["F1", "F2"]


def test_kitchen_run_stops_at_a_wall_and_at_another_item_and_off_by_default() -> None:
    base, top, points = _bar_scene()
    wall = box(2.05, -1.0, 2.30, 2.0)
    items, _report = tidy_plan_furniture([base, top], [], wall, 0.0, 1.0, FurnitureTidySettings(kitchen_run_ends_enabled=True), kitchen_points=points)
    assert max(p[0] for p in items[0].footprint) == pytest.approx(2.05, abs=0.01)
    base, top, points = _bar_scene()
    cupboard = _unit("F3", "cabinet", (2.09, 0.05, 2.6, 0.6), -0.02, 0.9)
    items, _report = tidy_plan_furniture([base, top, cupboard], [], None, 0.0, 1.0, FurnitureTidySettings(kitchen_run_ends_enabled=True), kitchen_points=points)
    assert max(p[0] for p in items[0].footprint) == pytest.approx(2.09, abs=0.01)
    base, top, points = _bar_scene()
    items, report = tidy_plan_furniture([base, top], [], None, 0.0, 1.0, FurnitureTidySettings(), kitchen_points=points)
    assert max(p[0] for p in items[0].footprint) == pytest.approx(1.987, abs=1e-6) and "kitchen_run_ends" not in report


def test_wall_points_behind_a_run_do_not_extend_it() -> None:
    # a wall-backed run: only its back side has points past the end (the wall), its front stops with the drawing
    base = _unit("F1", "kitchen_base", (0.013, 0.023, 1.987, 0.613), -0.02, 0.88)
    wall = box(-1.0, -0.20, 4.0, 0.023)
    points = np.vstack([_front(-0.5, 3.5, 0.02), _front(0.013, 1.987, 0.615)])
    items, report = tidy_plan_furniture([base], [], wall, 0.0, 1.0, FurnitureTidySettings(kitchen_run_ends_enabled=True), kitchen_points=points)
    assert max(p[0] for p in items[0].footprint) == pytest.approx(1.987, abs=1e-6) and "kitchen_run_ends" not in report


# --------------------------------------------------------------------------------------------------------------------------
# exterior thickness: window reveals before a pair-measured value (switch)
# --------------------------------------------------------------------------------------------------------------------------

def test_reveal_thickness_replaces_a_pair_measured_exterior_only_with_the_priority_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    import math
    from dataclasses import replace

    from shapely.geometry import box as _box

    from samcloud.ortho.vector.indoor import Opening
    import shapely

    def _mask(grid, polygons):
        rows, cols = np.mgrid[0:grid.height, 0:grid.width]
        xs, ys = grid.min_x + (cols + 0.5) * grid.pixel_size, grid.max_y - (rows + 0.5) * grid.pixel_size
        mask = np.zeros((grid.height, grid.width), dtype=bool)
        for polygon in polygons:
            mask |= shapely.contains_xy(polygon, xs, ys)
        return mask

    def _bits_raster(grid, polygons, bins):
        value = 0
        for item in bins:
            value |= 1 << item
        return np.where(_mask(grid, polygons), value, 0).astype(np.int64)

    def _entity(first, second):
        return {"type": "polyline", "points": [list(first), list(second)], "closed": False, "_source": "measured"}

    room = _box(0.0, 0.0, 6.0, 4.0)
    coords = list(room.exterior.coords)
    entities = [_entity(first, second) for first, second in zip(coords[:-1], coords[1:], strict=True)]
    entities[1] = _entity((6.0, 0.0), (6.0, 1.1))
    entities.append(_entity((6.0, 2.9), (6.0, 4.0)))
    grid = RasterGrid(-1.0, 5.0, 0.02, 400, 300)
    free = _mask(grid, [room])
    valid = _mask(grid, [room.buffer(0.05, join_style=2)])
    jambs = [_box(6.0, 1.08, 6.16, 1.12), _box(6.0, 2.88, 6.16, 2.92)]
    wall_bits = _bits_raster(grid, [*jambs, room.exterior.buffer(0.02)], tuple(range(2, 15)))
    evidence = dw.WallEvidence(wall_bits=wall_bits, all_bits=wall_bits, bins=16, storey_height=2.5, floor=free)
    window = Opening("WINDOW", (6.0, 2.0), 1.8, math.pi / 2.0, 0.04)
    real = dw._learn_thickness

    def measured(runs, samples, pairs, upm, settings):  # a thin pair measured on the exterior walls
        clusters, _value, stats = real(runs, samples, pairs, upm, settings)
        return clusters, 0.17 * upm, {**stats, "double_wall_exterior_measured": True, "double_wall_thickness_prior": False}

    monkeypatch.setattr(dw, "_learn_thickness", measured)
    settings = replace(dw.DoubleWallSettings(double_line=True), face_test=False, visibility_test=False, exterior_from_reveals=True,
                       unmeasured_thickness_m=0.0, exterior_reveal_min_jambs=2)
    plain = dw.build_double_walls(entities, [window], [room], free, valid, grid, 1.0, settings, evidence=evidence)
    assert plain.stats.get("double_wall_exterior_source") != "window-reveal"
    first = dw.build_double_walls(entities, [window], [room], free, valid, grid, 1.0, replace(settings, exterior_reveal_priority=True), evidence=evidence)
    assert first.stats.get("double_wall_exterior_source") == "window-reveal"
    assert abs(first.stats["double_wall_exterior_thickness_m"] - 0.40) <= 0.03
    few = dw.build_double_walls(entities, [window], [room], free, valid, grid, 1.0, replace(settings, exterior_reveal_priority=True, exterior_reveal_min_jambs=3), evidence=evidence)
    assert few.stats.get("double_wall_exterior_source") != "window-reveal"


def test_a_piece_facing_unscanned_space_is_kept() -> None:
    runs, faces, grid, evidence = _scene(stub_walls=False)
    observed = np.ones((grid.height, grid.width), dtype=bool)
    rows, cols = np.mgrid[0:grid.height, 0:grid.width]
    xs = grid.min_x + (cols + 0.5) * grid.pixel_size
    observed[xs > 2.2] = False  # nothing scanned beyond the free end piece
    removed = dw._peel_unsupported_stubs(runs, faces, [], evidence, grid, 1.0, dw.DoubleWallSettings(stub_peel=True), observed)
    assert removed == [] and len(runs) == 4
    runs, faces, grid, evidence = _scene(stub_walls=False)
    removed = dw._peel_unsupported_stubs(runs, faces, [], evidence, grid, 1.0, dw.DoubleWallSettings(stub_peel=True), np.ones((grid.height, grid.width), bool))
    assert len(removed) == 3

# --------------------------------------------------------------------------------------------------------------------------
# extend_free_ends is its own switch: independent of stub_peel and close_walls
# --------------------------------------------------------------------------------------------------------------------------

import hashlib  # noqa: E402
import json  # noqa: E402


def _switch_mask(grid: RasterGrid, polygons) -> np.ndarray:
    rows, cols = np.mgrid[0 : grid.height, 0 : grid.width]
    xs = grid.min_x + (cols + 0.5) * grid.pixel_size
    ys = grid.max_y - (rows + 0.5) * grid.pixel_size
    mask = np.zeros((grid.height, grid.width), dtype=bool)
    for polygon in polygons:
        x0, y0, x1, y1 = polygon.bounds
        mask |= (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
    return mask


def _switch_bits(grid: RasterGrid, lines, bins: int = 16) -> np.ndarray:
    bits = np.zeros((grid.height, grid.width), dtype=np.uint32)
    for a, b in lines:
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = np.linspace(0.0, 1.0, 4000)
        xy = a[None, :] + t[:, None] * (b - a)[None, :]
        rows = np.round((grid.max_y - xy[:, 1]) / grid.pixel_size - 0.5).astype(int)
        cols = np.round((xy[:, 0] - grid.min_x) / grid.pixel_size - 0.5).astype(int)
        inside = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
        bits[rows[inside], cols[inside]] = np.uint32((1 << bins) - 1)
    return bits


def _switch_entity(a, b) -> dict:
    return {
        "type": "polyline",
        "points": [list(a), list(b)],
        "closed": False,
        "_source": "measured",
    }


def _switch_scene():
    """An unsupported short chain (peel) and a long free end pointing at a crossing wall (extend)."""
    room = box(0.0, 0.0, 6.0, 4.0)
    grid = RasterGrid(min_x=-1.0, max_y=5.0, pixel_size=0.02, width=350, height=300)
    free = _switch_mask(grid, [room])
    valid = _switch_mask(grid, [room.buffer(0.05, join_style=2)])
    base = _switch_entity((-0.5, 0.0), (5.5, 0.0))
    upright = _switch_entity((1.5, 0.87), (1.5, 3.0))
    chain = [
        _switch_entity((3.5, 0.013), (3.5, 0.613)),
        _switch_entity((3.5, 0.613), (4.1, 0.613)),
        _switch_entity((4.1, 0.613), (4.1, 1.213)),
    ]
    wall_bits = _switch_bits(
        grid, [((-0.5, 0.0), (5.5, 0.0)), ((1.5, 0.87), (1.5, 3.0))]
    )
    # The gap the upright points across must not read as measured free floor or the extension is refused as a doorway.
    floor = np.zeros((grid.height, grid.width), dtype=bool)
    evidence = dw.WallEvidence(
        wall_bits=wall_bits, bins=16, storey_height=2.47, floor=floor
    )
    return [base, upright, *chain], [room], free, valid, grid, evidence


def _switch_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, object]]:
    calls: list[tuple[str, object]] = []
    for name, attribute in (
        ("peel", "_peel_unsupported_stubs"),
        ("merge_jogs", "_merge_jogs"),
        ("close_free_ends", "_close_free_ends"),
        ("extend_free_ends", "_extend_free_ends"),
    ):
        original = getattr(dw, attribute)

        def recorder(*args, _original=original, _name=name, **kwargs):
            result = _original(*args, **kwargs)
            calls.append((_name, len(result) if isinstance(result, list) else result))
            return result

        monkeypatch.setattr(dw, attribute, recorder)
    return calls


def _rounded(value: float) -> float:
    return round(float(value), 6)


def _switch_signature(result) -> str:
    """Hash of the sorted, rounded wall-body geometry and the switch statistics (no call list)."""
    payload = {
        "polygons": sorted(
            [
                [[_rounded(x), _rounded(y)] for x, y in polygon.exterior.coords],
                sorted(
                    [[_rounded(x), _rounded(y)] for x, y in ring.coords]
                    for ring in polygon.interiors
                ),
            ]
            for polygon in result.polygons
        ),
        "closed": sorted(
            [[[_rounded(x), _rounded(y)] for x, y in polygon.exterior.coords]]
            for polygon in result.closed_polygons
        ),
        "faces": sorted(
            [[[_rounded(x), _rounded(y)] for x, y in line.coords]]
            for line in result.faces
        ),
        "caps": sorted(
            [[[_rounded(x), _rounded(y)] for x, y in line.coords]]
            for line in result.caps
        ),
        "hatches": sorted(
            [
                [[_rounded(x), _rounded(y)] for x, y in hatch["points"]],
                sorted(
                    [[_rounded(x), _rounded(y)] for x, y in hole]
                    for hole in hatch["holes"]
                ),
            ]
            for hatch in result.hatches
        ),
        "stats": {
            key: result.stats.get(key)
            for key in (
                "double_wall_stubs_peeled",
                "double_wall_free_ends_extended",
                "double_wall_jogs_merged",
                "double_wall_closing_pieces",
                "double_wall_runs",
                "double_wall_bodies",
                "double_wall_faces",
                "double_wall_length_m",
                "double_wall_evidence_m",
                "double_wall_thickness_by_kind",
                "double_wall_measured_pairs",
            )
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()


# Captured on the unchanged (both switches ON, close_walls default True) pipeline before decoupling extend_free_ends.
_BOTH_ON_SIGNATURE = "5ce4cebccf34eec57ca015493bda7a0a8ea115deece8b8cd9ec0f50fe8069f3a"


def test_both_switches_on_keep_the_exact_output_and_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entities, rooms, free, valid, grid, evidence = _switch_scene()
    calls = _switch_calls(monkeypatch)
    settings = dw.DoubleWallSettings(
        stub_peel=True, extend_free_ends=True, face_test=False, visibility_test=False
    )
    result = dw.build_double_walls(
        entities, [], rooms, free, valid, grid, 1.0, settings, evidence=evidence
    )
    assert [name for name, _value in calls] == [
        "peel",
        "merge_jogs",
        "close_free_ends",
        "extend_free_ends",
    ]
    assert calls[0] == ("peel", 3)
    assert calls[-1] == ("extend_free_ends", 1)
    assert len(result.stats["double_wall_stubs_peeled"]) == 3
    assert result.stats["double_wall_free_ends_extended"] == 1
    assert _switch_signature(result) == _BOTH_ON_SIGNATURE


def test_stub_peel_alone_peels_and_does_not_extend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entities, rooms, free, valid, grid, evidence = _switch_scene()
    calls = _switch_calls(monkeypatch)
    settings = dw.DoubleWallSettings(
        stub_peel=True, extend_free_ends=False, face_test=False, visibility_test=False
    )
    result = dw.build_double_walls(
        entities, [], rooms, free, valid, grid, 1.0, settings, evidence=evidence
    )
    names = [name for name, _value in calls]
    assert "peel" in names
    assert "extend_free_ends" not in names
    assert len(result.stats["double_wall_stubs_peeled"]) == 3
    assert "double_wall_free_ends_extended" not in result.stats


def test_extend_free_ends_alone_runs_with_close_walls_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entities, rooms, free, valid, grid, evidence = _switch_scene()
    calls = _switch_calls(monkeypatch)
    settings = dw.DoubleWallSettings(
        stub_peel=False,
        close_walls=False,
        extend_free_ends=True,
        face_test=False,
        visibility_test=False,
    )
    result = dw.build_double_walls(
        entities, [], rooms, free, valid, grid, 1.0, settings, evidence=evidence
    )
    names = [name for name, _value in calls]
    assert "extend_free_ends" in names
    assert "peel" not in names
    assert "merge_jogs" not in names and "close_free_ends" not in names
    assert result.stats["double_wall_free_ends_extended"] == 1


def test_extend_free_ends_and_close_walls_defaults_unchanged() -> None:
    settings = dw.DoubleWallSettings()
    assert settings.stub_peel is False
    assert settings.extend_free_ends is False
    assert settings.close_walls is True
