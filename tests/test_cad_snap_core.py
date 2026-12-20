# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""samcloud.cad_snap core: line loading / quality gates, matching, the displacement field and the config overlay."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import Polygon

from samcloud.cad_snap.config import TypeSettings, cad_snap_fingerprint, load_cad_snap_settings, settings_from_mapping
from samcloud.cad_snap.field import Band, DisplacementField, band_for
from samcloud.cad_snap.lines import lines_from_arrays, load_lines3d, quality_mask
from samcloud.cad_snap.match import SnapDecision, SnapElement, match_element, weighted_median

WALL = TypeSettings(tolerance_m=0.15, max_shift_m=0.15, use_vertical_lines=True, classes=(((100,), ("*",)),))
CURB = TypeSettings(tolerance_m=0.25, max_shift_m=0.20, min_line_overlap_m=0.3, z_margin_m=0.3, conflict_gap_m=0.08, inlier_m=0.05,
                    min_shift_m=0.01, allow_rotation=True, max_rotation_deg=1.5, classes=(((74,), ("*",)),))


def _line(a, b, **columns):
    return lines_from_arrays(np.asarray([[a, b]], dtype=float), **{key: [value] for key, value in columns.items()})


def _lines(segments, classes=(100, 102), views=5):
    ends = np.asarray(segments, dtype=float)
    count = len(ends)
    return lines_from_arrays(ends, n_views=[views] * count, reproj_px=[0.4] * count, cloud_dist_m=[0.012] * count,
                             class_a=[classes[0]] * count, class_b=[classes[1]] * count)


def _wall(length=4.37, thickness=0.193):
    return SnapElement("wall:A", "wall", (0.113, 0.217), (1.0, 0.0), (0.0, length), (0.0, thickness), (0.0, 2.5))


# ---------------------------------------------------------------- lines


def test_quality_gates_reject_each_reason_once():
    ends = np.asarray([[[0, 0, 0], [1.3, 0, 0]]] * 5, dtype=float)
    lines = lines_from_arrays(ends, n_views=[5, 2, 5, 5, 5], reproj_px=[0.3, 0.3, 2.7, 0.3, 0.3],
                              cloud_dist_m=[0.01, 0.01, 0.01, 0.31, np.nan])
    keep, counts = quality_mask(lines, settings_from_mapping({}).quality)
    assert keep.tolist() == [True, False, False, False, True]
    assert counts["views"] == 1 and counts["reprojection"] == 1 and counts["cloud_distance"] == 1


def test_missing_lines_file_returns_none(tmp_path):
    assert load_lines3d(tmp_path / "lines3d" / "lines3d.npz") is None


def test_lines_npz_roundtrip_and_transform(tmp_path):
    path = tmp_path / "lines3d.npz"
    ends = np.asarray([[[1.13, 2.27, 0.31], [3.41, 2.29, 0.33]]])
    np.savez(path, endpoints=ends, n_views=np.asarray([4]), reproj_px=np.asarray([0.6]), cloud_dist_m=np.asarray([0.02]),
             class_a=np.asarray([100]), class_b=np.asarray([-1]), class_share_b=np.asarray([0.0]))
    lines = load_lines3d(path)
    assert lines is not None and len(lines) == 1 and int(lines.class_a[0]) == 100
    moved = lines.transformed(lambda points: points - np.asarray([1.0, 2.0, 0.0]))
    assert np.allclose(moved.endpoints[0, 0], [0.13, 0.27, 0.31])


# ---------------------------------------------------------------- matching


def test_wall_line_on_outer_face_gives_wall_shift():
    wall = _wall()
    lines = _lines([[[0.6, 0.217 + 0.193 + 0.071, 0.02], [3.7, 0.217 + 0.193 + 0.074, 0.03]]])
    decision = match_element(wall, lines, WALL)
    assert decision.snapped and decision.faces_hit == [1]
    assert decision.shift == pytest.approx(0.0725, abs=0.003)


def test_tolerance_rejects_far_line():
    lines = _lines([[[0.6, 0.217 - 0.213, 0.02], [3.7, 0.217 - 0.209, 0.03]]])
    decision = match_element(_wall(), lines, WALL)
    assert not decision.snapped and decision.reason == "no_line"


def test_conflicting_lines_do_not_snap():
    # one line says "move the wall 6 cm outwards" (outer face), the other "6 cm inwards" (inner face)
    lines = _lines([[[0.4, 0.217 + 0.193 + 0.061, 1.0], [2.2, 0.217 + 0.193 + 0.063, 1.0]], [[2.3, 0.217 - 0.058, 1.0], [4.1, 0.217 - 0.061, 1.0]]])
    decision = match_element(_wall(), lines, WALL)
    assert not decision.snapped and decision.reason == "conflicting_lines"


def test_class_context_and_overlap_rules():
    furniture = _lines([[[0.6, 0.217 - 0.05, 0.4], [3.7, 0.217 - 0.05, 0.4]]], classes=(117, 117))
    assert match_element(_wall(), furniture, WALL).reason == "class_context"
    short = _lines([[[0.6, 0.217 - 0.05, 0.4], [1.1, 0.217 - 0.05, 0.4]]])
    assert match_element(_wall(), short, WALL).reason == "insufficient_overlap"


def test_line_inside_an_opening_of_the_wall_solid_is_ignored():
    sill = _lines([[[1.0, 0.217 + 0.0965, 0.9], [2.4, 0.217 + 0.0961, 0.9]]], classes=(104, 100))
    wall = _wall()
    assert match_element(wall, sill, WALL).snapped  # a face line 9.6 cm inside the old wall is a valid candidate
    wall.meta["exclude_t"] = [(0.7, 2.5)]  # ...but not inside a window opening
    assert match_element(wall, sill, WALL).reason == "no_line"


def test_angle_and_height_gates():
    oblique = _lines([[[0.6, 0.217, 1.0], [3.7, 0.217 + 3.1 * math.tan(math.radians(7.3)), 1.0]]])
    assert match_element(_wall(), oblique, WALL).reason == "no_line"
    above = _lines([[[0.6, 0.217 + 0.05, 3.2], [3.7, 0.217 + 0.05, 3.2]]])
    assert match_element(_wall(), above, WALL).reason == "no_line"


def test_too_large_shift_is_rejected_not_clamped():
    capped = TypeSettings(tolerance_m=0.15, max_shift_m=0.05, classes=())
    lines = _lines([[[0.6, 0.217 - 0.121, 0.4], [3.7, 0.217 - 0.123, 0.4]]])
    decision = match_element(_wall(), lines, capped)
    assert not decision.snapped and decision.reason == "shift_too_large" and decision.extra["proposed_shift_m"] == pytest.approx(0.122, abs=0.002)


def test_rotation_from_two_lines():
    curb = SnapElement.from_segment("curb:1", "curb", (10.31, 5.17), (20.43, 5.17), z_range=(0.0, 0.2))
    angle = math.radians(0.6)
    segments = [[[11.0, 5.17 + 0.08 + (11.0 - 15.37) * math.tan(angle), 0.1], [14.0, 5.17 + 0.08 + (14.0 - 15.37) * math.tan(angle), 0.1]],
                [[16.5, 5.17 + 0.08 + (16.5 - 15.37) * math.tan(angle), 0.1], [19.9, 5.17 + 0.08 + (19.9 - 15.37) * math.tan(angle), 0.1]]]
    decision = match_element(curb, _lines(segments, classes=(74, 11)), CURB)
    assert decision.snapped
    assert decision.rotation_deg == pytest.approx(0.6, abs=0.05)
    assert decision.offset_at(15.37 - 10.31) == pytest.approx(0.08, abs=0.005)


def test_vertical_jamb_line():
    jamb = SnapElement("jamb:1", "opening_jamb", (1.213, 0.0), (0.0, -1.0), (0.0, 0.197), (0.0,), (0.0, 2.5), True)
    settings = TypeSettings(tolerance_m=0.10, max_shift_m=0.10, min_vertical_m=0.5, inlier_m=0.03, conflict_gap_m=0.04, classes=())
    lines = _lines([[[1.213 + 0.041, -0.093, 0.91], [1.213 + 0.043, -0.094, 2.04]]])
    decision = match_element(jamb, lines, settings)
    assert decision.snapped
    # jamb normal = (1, 0): +x
    assert decision.shift == pytest.approx(0.042, abs=0.002)


def test_weighted_median():
    assert weighted_median(np.asarray([0.0, 1.0, 5.0]), np.asarray([1.0, 3.0, 1.0])) == 1.0


# ---------------------------------------------------------------- field


def _moved(element, shift, margin=0.03):
    return band_for(element, SnapDecision(element.id, element.type, True, "snapped", shift=shift, t_center=0.5 * sum(element.t_range)), margin)


def test_field_corner_intersection_and_slide():
    north = SnapElement.from_segment("n", "wall", (0.0, 3.17), (4.03, 3.17))
    east = SnapElement.from_segment("e", "wall", (4.03, 0.0), (4.03, 3.17))
    field = DisplacementField([_moved(north, 0.073), band_for(east, None, 0.03)])
    moved = field.apply(np.asarray([[4.03, 3.17], [2.0, 3.17], [4.03, 1.5], [1.0, 1.0]]))
    assert np.allclose(moved[0], [4.03, 3.243])  # corner slides along the static east wall
    assert np.allclose(moved[1], [2.0, 3.243])
    assert np.allclose(moved[2:], [[4.03, 1.5], [1.0, 1.0]])
    both = DisplacementField([_moved(north, 0.073), _moved(east, -0.041)])
    # east wall normal is (-1, 0): a shift of -0.041 moves it to +x
    assert np.allclose(both.apply(np.asarray([[4.03, 3.17]]))[0], [4.03 + 0.041, 3.243])


def test_field_keeps_shared_vertices_shared_and_polygons_closed():
    north = SnapElement.from_segment("n", "wall", (0.0, 3.17), (4.03, 3.17))
    field = DisplacementField([_moved(north, 0.05)])
    first = Polygon([(0, 0), (4.03, 0), (4.03, 3.17), (0, 3.17)])
    second = Polygon([(0, 3.17), (4.03, 3.17), (4.03, 5.0), (0, 5.0)])
    a, b = field.apply_polygon(first), field.apply_polygon(second)
    assert a.is_valid and b.is_valid
    assert a.intersection(b).area == pytest.approx(0.0, abs=1e-9)
    assert a.area + b.area == pytest.approx(first.area + second.area, rel=1e-9)


def test_field_without_moves_is_identity():
    field = DisplacementField([Band("x", np.zeros(2), np.asarray([1.0, 0.0]), 0.0, 1.0, -0.1, 0.1)])
    points = np.asarray([[0.5, 0.0, 7.0]])
    assert np.array_equal(field.apply(points), points)


# ---------------------------------------------------------------- config


def test_overlay_enables_snap(tmp_path, monkeypatch):
    overlay = tmp_path / "overlay.yml"
    overlay.write_text("cad_snap:\n  enabled: true\n  types:\n    wall:\n      tolerance_m: 0.11\n", encoding="utf-8")
    monkeypatch.delenv("SAMCLOUD_CONFIG_OVERLAY", raising=False)
    shipped = load_cad_snap_settings()  # on by default since 2026-11-28: indoor wall + opening_jamb only
    assert shipped.enabled is True
    assert [name for name, value in shipped.types.items() if value.enabled] == ["wall", "opening_jamb"]
    off = tmp_path / "off.yml"
    off.write_text("cad_snap:\n  enabled: false\n", encoding="utf-8")
    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(off))
    assert load_cad_snap_settings().enabled is False
    assert cad_snap_fingerprint(tmp_path) is None
    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(overlay))
    settings = load_cad_snap_settings()
    assert settings.enabled is True
    assert settings.type("wall").tolerance_m == 0.11
    assert settings.type("wall").max_shift_m == 0.08  # untouched keys keep the file value
    assert cad_snap_fingerprint(tmp_path) is not None


def test_degenerate_element_is_reported_not_raised():
    from samcloud.cad_snap.match import try_element

    skipped = []
    element = try_element(skipped, "wall:X", "wall", lambda: SnapElement.from_segment("wall:X", "wall", (1.3, 2.7), (1.3, 2.7)))
    assert element is None and skipped[0].reason == "invalid_element" and not skipped[0].snapped
    good = try_element(skipped, "wall:Y", "wall", lambda: SnapElement.from_segment("wall:Y", "wall", (1.3, 2.7), (4.1, 2.7)))
    assert good is not None and len(skipped) == 1


def test_horizontal_lines_above_the_cut_are_ignored():
    facade = SnapElement.from_segment("b", "building_outline", (0.0, 0.0), (8.2, 0.0), z_range=(0.0, 5.0))
    settings = TypeSettings(tolerance_m=0.3, max_shift_m=0.25, horizontal_max_rel_z=0.75, min_shift_m=0.01, classes=())
    eave = _lines([[[0.7, -0.113, 4.98], [7.6, -0.109, 4.99]]], classes=(6, -1))
    assert match_element(facade, eave, settings).reason == "no_line"
    base = _lines([[[0.7, -0.071, 0.31], [7.6, -0.069, 0.33]]], classes=(6, 2))
    decision = match_element(facade, base, settings)
    assert decision.snapped and decision.shift == pytest.approx(-0.07, abs=0.003)


# ---------------------------------------------------------------- round 2: class ids, evidence strength, curb axis


def test_samcloud_class_ids_are_mapped_to_las_codes(tmp_path, monkeypatch):
    from samcloud.cad_snap import lines as lines_module
    from samcloud.cad_snap.lines import with_class_codes

    # indoor class list order: 0 unknown, 1 construction material, 2 wall, 3 ceiling, 4 floor, 5 door, 6 window ...
    codes = np.asarray([1, 180, 100, 101, 102, 103, 104, 105], dtype=np.int64)
    monkeypatch.setattr(lines_module, "project_class_codes", lambda project, class_set="": codes)
    ids = lines_from_arrays(np.zeros((3, 2, 3)), class_a=[2, 6, 0], class_b=[4, -1, 9], class_space="samcloud_id")
    mapped, info = with_class_codes(ids, tmp_path)
    assert mapped.class_a.tolist() == [100, 104, -1] and mapped.class_b.tolist() == [102, -1, -1]
    assert mapped.class_space == "las_code" and info.startswith("samcloud_id")
    same, info = with_class_codes(lines_from_arrays(np.zeros((1, 2, 3)), class_a=[74], class_b=[11]), tmp_path)
    assert same.class_a.tolist() == [74] and info == "las_code"
    unknown, reason = with_class_codes(lines_from_arrays(np.zeros((1, 2, 3)), class_space="rgb"), tmp_path)
    assert unknown is None and "class_id_space" in reason


def test_class_id_space_from_the_json_sidecar(tmp_path):
    import json

    np.savez(tmp_path / "lines3d.npz", endpoints=np.zeros((1, 2, 3)), class_a=np.asarray([2]), class_b=np.asarray([4]))
    assert load_lines3d(tmp_path / "lines3d.npz").class_space == "samcloud_id"  # what samcloud.lines3d writes
    (tmp_path / "lines3d.json").write_text(json.dumps({"frame_kind": "cloud_file", "class_id_space": "las_code", "class_set": "indoor"}), encoding="utf-8")
    loaded = load_lines3d(tmp_path / "lines3d.npz")
    assert loaded.class_space == "las_code" and loaded.class_set == "indoor"


def test_classes_json_fallback_matches_the_indoor_class_list(tmp_path):
    from samcloud.cad_snap.lines import project_class_codes

    codes = project_class_codes(tmp_path, "indoor")  # no classified.ply in tmp_path: config/classes.json order
    assert codes[2] == 100 and codes[3] == 101 and codes[4] == 102 and codes[5] == 103 and codes[6] == 104


def test_single_weak_line_is_not_enough():
    strong = TypeSettings(tolerance_m=0.15, max_shift_m=0.08, min_lines=2, single_line_min_views=5, classes=())
    one = _lines([[[0.6, 0.217 - 0.041, 0.4], [3.7, 0.217 - 0.043, 0.4]]], views=3)
    assert match_element(_wall(), one, strong).reason == "weak_evidence"
    seen_often = _lines([[[0.6, 0.217 - 0.041, 0.4], [3.7, 0.217 - 0.043, 0.4]]], views=7)
    assert match_element(_wall(), seen_often, strong).snapped
    two = _lines([[[0.6, 0.217 - 0.041, 0.4], [2.0, 0.217 - 0.043, 0.4]], [[2.1, 0.217 - 0.042, 2.2], [3.9, 0.217 - 0.040, 2.2]]], views=3)
    assert match_element(_wall(), two, strong).snapped


def test_confirming_lines_keep_the_cad_position():
    keep = TypeSettings(tolerance_m=0.15, max_shift_m=0.08, keep_share=0.25, conflict_share=0.6, classes=())
    lines = _lines([[[0.6, 0.217 - 0.052, 0.4], [3.1, 0.217 - 0.051, 0.4]], [[3.2, 0.217 + 0.004, 0.4], [4.3, 0.217 + 0.003, 0.4]]])
    decision = match_element(_wall(), lines, keep)
    assert not decision.snapped and decision.reason == "aligned" and decision.extra["confirming_share"] > 0.25


def test_wall_horizontal_lines_need_junction_classes_and_room_side():
    wall = _wall()
    wall.meta["room_side"] = -1.0  # room below face 0 (the wall body lies towards +normal)
    rules = TypeSettings(tolerance_m=0.12, max_shift_m=0.08, horizontal_classes=(((100,), (101, 102)),), horizontal_room_side_only=True,
                         classes=(((100,), ("*",)),))
    panel = _lines([[[0.6, 0.217 - 0.03, 1.2], [3.7, 0.217 - 0.03, 1.2]]], classes=(100, 117))
    assert match_element(wall, panel, rules).reason == "class_context"
    behind = _lines([[[0.6, 0.217 + 0.06, 0.01], [3.7, 0.217 + 0.06, 0.01]]], classes=(100, 102))
    assert match_element(wall, behind, rules).reason == "no_line"
    in_room = _lines([[[0.6, 0.217 - 0.03, 0.01], [3.7, 0.217 - 0.03, 0.01]]], classes=(100, 102))
    assert match_element(wall, in_room, rules).shift == pytest.approx(-0.03, abs=0.002)


def test_curb_axis_needs_both_edges_and_uses_their_mean():
    curb = SnapElement.from_segment("curb:1", "curb", (10.31, 5.17), (20.43, 5.17), faces=(-0.06, 0.06), z_range=(0.0, 0.2))
    axis = TypeSettings(tolerance_m=0.2, max_shift_m=0.08, min_line_overlap_m=0.3, z_margin_m=0.3, conflict_gap_m=0.08, inlier_m=0.04,
                        two_face_axis=True, classes=())
    one_edge = _lines([[[11.0, 5.17 - 0.06 + 0.047, 0.1], [19.9, 5.17 - 0.06 + 0.045, 0.1]]], classes=(74, 11))
    assert match_element(curb, one_edge, axis).reason == "one_face_only"
    both = _lines([[[11.0, 5.17 - 0.06 + 0.047, 0.1], [19.9, 5.17 - 0.06 + 0.045, 0.1]],
                   [[11.2, 5.17 + 0.06 + 0.031, 0.12], [19.7, 5.17 + 0.06 + 0.033, 0.12]]], classes=(74, 11))
    decision = match_element(curb, both, axis)
    assert decision.snapped and decision.shift == pytest.approx(0.039, abs=0.003) and sorted(set(decision.faces_hit)) == [0, 1]


def test_direct_lines3d_construction_without_kind():
    from samcloud.cad_snap.lines import Lines3D

    count = 3
    lines = Lines3D(
        endpoints=np.zeros((count, 2, 3)), n_views=np.full(count, 5), reproj_px=np.zeros(count),
        cloud_dist_m=np.zeros(count), class_a=np.full(count, -1), class_b=np.full(count, -1),
        class_share_b=np.zeros(count), ids=np.arange(count),
    )
    assert lines.kind.tolist() == [-1, -1, -1]
    assert lines.kind_share.tolist() == [0.0, 0.0, 0.0]
    assert len(lines.subset(np.array([True, False, True])).kind) == 2
