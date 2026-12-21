# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""WP3 kind-matched snap evidence: wall_floor / wall_ceiling / opening_edge types, the _line_kind_ok gate,
old lines3d files without kind columns, and the per-type report summary (synthetic plan, CPU only)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from samcloud.cad_snap.config import DEFAULT_TYPES, TypeSettings, settings_from_mapping
from samcloud.cad_snap.indoor import snap_indoor_plan
from samcloud.cad_snap.lines import lines_from_arrays, load_lines3d
from samcloud.cad_snap.match import SnapElement, _line_kind_ok
from samcloud.dxf.las_source import Frame
from samcloud.lines3d.boundaries import (
    KIND_HEAD,
    KIND_JAMB,
    KIND_UNKNOWN,
    KIND_WALL_CEILING,
    KIND_WALL_FLOOR,
)
from samcloud.ortho.vector.indoor import Opening

X0, X1, Y0, Y1, T = 0.013, 4.043, 0.021, 3.191, 0.197
WIN_L, WIN_R = 1.213, 2.317
NORTH = [
    [[0.51, Y1 + 0.073 + 0.002, 0.021], [3.43, Y1 + 0.073 - 0.003, 0.018]]
]  # wall-floor line, wall 7.3 cm further out
# geometry-test settings for the generic wall (as in tests/test_cad_snap_indoor.py): one line is enough
_PERMISSIVE = {
    "min_lines": 1,
    "single_line_min_views": 0,
    "keep_share": 1.01,
    "min_overlap_m": 1.0,
    "min_overlap_fraction": 0.5,
    "max_shift_m": 0.15,
    "horizontal_classes": [],
    "horizontal_room_side_only": False,
    "move_far_face": True,
}
# wall_floor as the coordinator's contract asks: enabled, room-side rule off, one line seen twice is enough
_WALL_FLOOR_ON = {
    "enabled": True,
    "horizontal_room_side_only": False,
    "min_lines": 1,
    "single_line_min_views": 2,
}


def _piece(face, face_b):
    return {
        "face": [list(p) for p in face],
        "face_b": [list(p) for p in face_b],
        "thickness": T,
        "kind": "exterior",
        "evidence": "face",
        "solid_normal": [0.0, 0.0],
    }


def _plan(head_m=None):
    """The synthetic room of tests/test_cad_snap_indoor.py: double walls, one window in the south wall."""
    pieces = [
        _piece(
            [(X0 - T, Y0), (WIN_L, Y0)], [(X0 - T, Y0 - T), (WIN_L, Y0 - T)]
        ),  # south, left of the window
        _piece(
            [(WIN_R, Y0), (X1 + T, Y0)], [(WIN_R, Y0 - T), (X1 + T, Y0 - T)]
        ),  # south, right of the window
        _piece(
            [(X0 - T, Y1), (X1 + T, Y1)], [(X0 - T, Y1 + T), (X1 + T, Y1 + T)]
        ),  # north
        _piece(
            [(X0, Y0 - T), (X0, Y1 + T)], [(X0 - T, Y0 - T), (X0 - T, Y1 + T)]
        ),  # west
        _piece(
            [(X1, Y0 - T), (X1, Y1 + T)], [(X1 + T, Y0 - T), (X1 + T, Y1 + T)]
        ),  # east
    ]
    room = box(X0, Y0, X1, Y1)
    body = (
        box(X0 - T, Y0 - T, X1 + T, Y1 + T)
        .difference(room)
        .difference(box(WIN_L, Y0 - T, WIN_R, Y0))
    )
    assert isinstance(body, Polygon) and body.is_valid
    width = WIN_R - WIN_L
    centre = (0.5 * (WIN_L + WIN_R), Y0)
    window = Opening("WINDOW", centre, width, 0.0, T)
    if head_m is not None:
        window = replace(window, head_m=head_m)  # anchor for the z-only head snap
    ring = [list(p) for p in body.exterior.coords[:-1]]
    layers = {
        "A-WALL": [{"type": "polyline", "points": ring, "closed": True, "holes": []}],
        "A-WALL-PATT": [{"type": "hatch", "points": ring}],
        "A-AREA": [
            {
                "type": "polyline",
                "points": [list(p) for p in room.exterior.coords[:-1]],
                "closed": True,
                "holes": [],
            }
        ],
        "A-WIND": [
            {
                "type": "insert",
                "name": "WINDOW",
                "point": [WIN_L, Y0],
                "rotation": 0.0,
                "xscale": width,
                "yscale": T,
                "_opening_center": list(centre),
                "_on_face": True,
            },
            {
                "type": "line",
                "start": [centre[0], Y0],
                "end": [centre[0], Y0 - T],
                "_mullion": True,
                "_opening_center": list(centre),
            },
        ],
        "A-ANNO": [
            {
                "type": "text",
                "text": "Raum",
                "point": [2.0, 1.6],
                "height": 0.12,
                "rotation": 0.0,
            }
        ],
    }
    return layers, [window], [room], pieces, [body]


def _lines(
    segments, classes, kinds=None, shares=None, views=5, frame_kind="cloud_file"
):
    ends = np.asarray(segments, dtype=float)
    count = len(ends)
    columns = {}
    if kinds is not None:
        columns["kind"] = list(kinds)
    if shares is not None:
        columns["kind_share"] = list(shares)
    if not isinstance(views, (list, tuple)):
        views = [views] * count
    return lines_from_arrays(
        ends,
        n_views=list(views),
        reproj_px=[0.4] * count,
        cloud_dist_m=[0.011] * count,
        class_a=[c[0] for c in classes],
        class_b=[c[1] for c in classes],
        frame_kind=frame_kind,
        **columns,
    )


def _run(lines, workdir, settings, plan=None, report_dir=None, free_space=None):
    layers, openings, rooms, pieces, bodies = plan or _plan()
    return snap_indoor_plan(
        workdir,
        frame=Frame(np.zeros(3)),
        units_per_metre=1.0,
        floor_z=0.0,
        ceiling_z=2.5,
        layers=layers,
        openings=openings,
        rooms=rooms,
        wall_pieces=pieces,
        wall_bodies=bodies,
        settings=settings,
        lines=lines,
        report_dir=report_dir,
        free_space=free_space,
    )


def _wall_floor_line(share=0.9, views=3):
    """Horizontal wall|floor junction line 4 cm inside the north wall's room face, at floor height."""
    return _lines(
        [[[0.51, Y1 - 0.041, 0.021], [3.43, Y1 - 0.039, 0.018]]],
        [(100, 102)],
        kinds=[KIND_WALL_FLOOR],
        shares=[share],
        views=views,
    )


def _settings(wall_floor=None, wall_ceiling=None, opening_edge=None, wall=None):
    types = {}
    if wall is not None:
        types["wall"] = wall
    if wall_floor is not None:
        types["wall_floor"] = wall_floor
    if wall_ceiling is not None:
        types["wall_ceiling"] = wall_ceiling
    if opening_edge is not None:
        types["opening_edge"] = opening_edge
    return settings_from_mapping({"enabled": True, "types": types})


# --------------------------------------------------------------------------------------------------------------
# 1) a KIND_WALL_FLOOR line snaps the wall when wall_floor is enabled; the generic wall alone rejects it
# --------------------------------------------------------------------------------------------------------------


def test_wall_floor_kind_line_snaps_wall_and_disabled_leaves_plan(tmp_path):
    plan = _plan()
    layers, openings, rooms, pieces, bodies = plan
    enabled = _run(
        _wall_floor_line(),
        tmp_path / "on",
        _settings(wall_floor=dict(_WALL_FLOOR_ON)),
        plan=plan,
        report_dir=tmp_path / "on" / "report",
    )
    assert enabled.applied
    base = next(
        item for item in enabled.decisions if item.type == "wall" and item.snapped
    )
    assert base.shift_m == pytest.approx(
        -0.040, abs=0.003
    )  # the room face follows the junction line inwards
    assert base.extra["evidence"] == "wall_floor" and base.extra["moved_faces"] == [0]
    clone = next(
        item for item in enabled.decisions if item.type == "wall_floor" and item.snapped
    )
    assert clone.extra["base"] == base.id and clone.shift_m == pytest.approx(
        -0.040, abs=0.003
    )
    assert enabled.report["summary"]["wall_floor"]["snapped"] >= 1
    # room, wall piece and body moved with the snapped face; the far face and the other walls stay
    assert enabled.rooms[0].bounds[3] == pytest.approx(Y1 - 0.040, abs=0.003)
    assert enabled.rooms[0].bounds[:3] == pytest.approx((X0, Y0, X1), abs=1e-9)
    piece = enabled.wall_pieces[2]
    assert np.allclose(np.asarray(piece["face"])[:, 1], Y1 - 0.040, atol=0.003)
    assert np.allclose(
        np.asarray(piece["face_b"])[:, 1], Y1 + T
    )  # far face has no line and stays
    assert piece["thickness"] == pytest.approx(T + 0.040, abs=0.003)
    body = enabled.wall_bodies[0]
    assert body.is_valid and body.intersection(enabled.rooms[0]).area == pytest.approx(
        0.0, abs=1e-9
    )
    assert body.area == pytest.approx(bodies[0].area + (X1 - X0) * 0.040, rel=1e-6)
    assert enabled.layers["A-AREA"][0]["points"] == [
        list(map(float, p)) for p in enabled.rooms[0].exterior.coords[:-1]
    ]

    # the same mapping with wall_floor disabled: the generic wall (min_lines 2 / single_line_min_views 5) rejects
    # the single 3-view line and the plan comes back untouched
    off_plan = _plan()
    off_layers, off_openings, off_rooms, off_pieces, off_bodies = off_plan
    disabled = _run(
        _wall_floor_line(),
        tmp_path / "off",
        _settings(wall_floor={**_WALL_FLOOR_ON, "enabled": False}),
        plan=off_plan,
        report_dir=tmp_path / "off" / "report",
    )
    assert not disabled.applied
    assert not any(item.snapped for item in disabled.decisions)
    assert "weak_evidence" in {
        item.reason for item in disabled.decisions if item.type == "wall"
    }
    assert disabled.rooms[0].equals_exact(off_rooms[0], 0.0)
    assert disabled.layers == off_layers
    assert np.array_equal(
        np.asarray(disabled.wall_pieces[2]["face"]), np.asarray(off_pieces[2]["face"])
    )
    assert disabled.wall_bodies[0].equals_exact(off_bodies[0], 0.0)
    assert (
        "wall_floor" not in disabled.report["summary"]
    )  # no clones are built for a disabled type


# --------------------------------------------------------------------------------------------------------------
# 2) a KIND_WALL_FLOOR line below min_kind_share is ignored
# --------------------------------------------------------------------------------------------------------------


def test_wall_floor_line_below_min_kind_share_is_ignored(tmp_path):
    plan = _plan()
    layers, openings, rooms, pieces, bodies = plan
    outcome = _run(
        _wall_floor_line(share=0.3),
        tmp_path,
        _settings(wall_floor=dict(_WALL_FLOOR_ON)),
        plan=plan,
    )
    assert not outcome.applied
    clone = next(item for item in outcome.decisions if item.type == "wall_floor")
    assert (
        not clone.snapped
        and clone.reason in {"no_line", "weak_evidence"}
        and clone.candidates == 0
    )
    assert not any(item.snapped for item in outcome.decisions if item.type == "wall")
    assert outcome.rooms[0].equals_exact(rooms[0], 0.0)
    assert outcome.layers == layers
    assert np.array_equal(
        np.asarray(outcome.wall_pieces[2]["face"]), np.asarray(pieces[2]["face"])
    )


# --------------------------------------------------------------------------------------------------------------
# 3) opening edges: a KIND_JAMB line moves the jamb, a KIND_HEAD line sets the head height
# --------------------------------------------------------------------------------------------------------------


def test_opening_edge_jamb_and_head_lines_move_opening(tmp_path):
    plan = _plan(head_m=2.1)
    jamb = [
        [WIN_L + 0.041, Y0 - 0.5 * T + 0.004, 0.913],
        [WIN_L + 0.043, Y0 - 0.5 * T + 0.003, 2.047],
    ]
    head = [
        [WIN_L - 0.10, Y0 - 0.5 * T, 0.0 + 2.1 + 0.04],
        [WIN_R + 0.10, Y0 - 0.5 * T, 0.0 + 2.1 + 0.04],
    ]
    lines = _lines(
        [jamb, head],
        [(104, 100), (103, 100)],
        kinds=[KIND_JAMB, KIND_HEAD],
        shares=[0.9, 0.9],
        views=5,
    )
    outcome = _run(
        lines,
        tmp_path,
        _settings(
            opening_edge={"enabled": True, "min_lines": 1, "single_line_min_views": 2}
        ),
        plan=plan,
    )
    assert outcome.applied
    window = outcome.openings[0]
    # the left jamb followed its line 4.2 cm along the wall: the opening got narrower, the right jamb stayed
    assert window.width == pytest.approx(WIN_R - WIN_L - 0.042, abs=0.002)
    assert window.center[0] == pytest.approx(0.5 * (WIN_L + WIN_R) + 0.021, abs=0.001)
    assert window.center[1] == pytest.approx(Y0)
    left_piece = np.asarray(outcome.wall_pieces[0]["face"])
    assert left_piece[1, 0] == pytest.approx(
        WIN_L + 0.042, abs=0.002
    )  # moved towards the room centre (+x)
    assert left_piece[1, 0] == pytest.approx(
        window.center[0] - 0.5 * window.width, abs=1e-9
    )
    assert np.asarray(outcome.wall_pieces[1]["face"])[0, 0] == pytest.approx(
        WIN_R, abs=1e-9
    )
    # the head line lifted head_m from 2.10 to its measured height (z-only snap)
    assert window.head_m == pytest.approx(2.14, abs=0.005)
    assert window.height_source == "lines3d_head"
    # decisions: the base jamb snapped through its opening_edge clone, the head decision is z-only
    base_jamb = next(item for item in outcome.decisions if item.id == "jamb:O001L")
    assert base_jamb.snapped and base_jamb.extra["evidence"] == "opening_edge"
    assert base_jamb.shift_m == pytest.approx(-0.042, abs=0.002)
    head_decision = next(item for item in outcome.decisions if item.id == "head:O001")
    assert head_decision.type == "opening_edge" and head_decision.snapped
    assert head_decision.shift_m == pytest.approx(0.04, abs=0.005)
    right_jamb = next(item for item in outcome.decisions if item.id == "jamb:O001R")
    assert not right_jamb.snapped
    # the DXF symbol follows the opening
    insert = outcome.layers["A-WIND"][0]
    assert insert["xscale"] == pytest.approx(window.width)
    assert insert["point"][0] == pytest.approx(left_piece[1, 0])
    assert insert["_opening_center"] == pytest.approx(list(window.center))


# --------------------------------------------------------------------------------------------------------------
# 4) an old lines3d npz without kind / kind_share behaves as if the kind types were disabled
# --------------------------------------------------------------------------------------------------------------


def test_old_lines_npz_without_kind_matches_disabled_types(tmp_path):
    folder = tmp_path / "lines3d"
    folder.mkdir()
    jamb = [
        [WIN_L + 0.041, Y0 - 0.5 * T + 0.004, 0.913],
        [WIN_L + 0.043, Y0 - 0.5 * T + 0.003, 2.047],
    ]
    np.savez(
        folder / "lines3d.npz",
        endpoints=np.asarray(NORTH + [jamb], dtype=float),
        n_views=np.asarray([5, 5]),
        reproj_px=np.asarray([0.4, 0.4]),
        cloud_dist_m=np.asarray([0.011, 0.011]),
        class_a=np.asarray([100, 104]),
        class_b=np.asarray([102, 100]),
        class_share_b=np.asarray([0.0, 0.0]),
    )
    (folder / "lines3d.json").write_text(
        json.dumps({"frame_kind": "cloud_file", "class_id_space": "las_code"}),
        encoding="utf-8",
    )
    loaded = load_lines3d(folder / "lines3d.npz")
    assert loaded is not None and len(loaded) == 2
    assert loaded.kind.dtype == np.int64 and (loaded.kind == KIND_UNKNOWN).all()
    assert loaded.kind_share.dtype == np.float64 and (loaded.kind_share == 0.0).all()
    bare = lines_from_arrays(np.zeros((2, 2, 3)))
    assert (bare.kind == KIND_UNKNOWN).all() and (bare.kind_share == 0.0).all()

    kinds_on = _settings(
        wall=_PERMISSIVE,
        wall_floor={"enabled": True},
        wall_ceiling={"enabled": True},
        opening_edge={"enabled": True},
    )
    kinds_off = _settings(
        wall=_PERMISSIVE,
        wall_floor={"enabled": False},
        wall_ceiling={"enabled": False},
        opening_edge={"enabled": False},
    )
    with_kinds = _run(loaded, tmp_path / "on", kinds_on, plan=_plan())
    without_kinds = _run(loaded, tmp_path / "off", kinds_off, plan=_plan())
    # the base types fire on the class evidence exactly as before; no kind evidence can fire on kind = -1
    assert with_kinds.applied and with_kinds.applied == without_kinds.applied
    assert with_kinds.rooms[0].equals_exact(without_kinds.rooms[0], 0.0)
    assert with_kinds.rooms[0].bounds[3] == pytest.approx(
        Y1 + 0.073, abs=0.004
    )  # the wall really snapped
    assert with_kinds.layers == without_kinds.layers
    assert with_kinds.openings == without_kinds.openings
    assert with_kinds.wall_bodies[0].equals_exact(without_kinds.wall_bodies[0], 0.0)
    for a, b in zip(with_kinds.wall_pieces, without_kinds.wall_pieces, strict=True):
        assert np.array_equal(np.asarray(a["face"]), np.asarray(b["face"]))
        assert np.array_equal(np.asarray(a["face_b"]), np.asarray(b["face_b"]))
        assert a["thickness"] == b["thickness"]
    for name in ("wall", "opening_jamb"):
        assert (
            with_kinds.report["summary"][name] == without_kinds.report["summary"][name]
        )
        assert with_kinds.report["summary"][name]["snapped"] == 1
    for name in ("wall_floor", "wall_ceiling", "opening_edge"):
        assert with_kinds.report["summary"][name]["snapped"] == 0
        assert name not in without_kinds.report["summary"]


# --------------------------------------------------------------------------------------------------------------
# 5) the report summary counts the new types and the JSON round-trips
# --------------------------------------------------------------------------------------------------------------


def test_report_summary_counts_kind_types_and_roundtrips(tmp_path):
    report_dir = tmp_path / "report"
    outcome = _run(
        _wall_floor_line(),
        tmp_path,
        _settings(wall_floor=dict(_WALL_FLOOR_ON)),
        report_dir=report_dir,
    )
    assert outcome.report_path == report_dir / "snap_report.json"
    assert outcome.report_path.is_file()
    loaded = json.loads(outcome.report_path.read_text(encoding="utf-8"))
    assert loaded == outcome.report  # write_report round-trips the in-memory report
    entry = loaded["summary"]["wall_floor"]
    assert entry["elements"] >= 1
    assert isinstance(entry["snapped"], int) and entry["snapped"] >= 1
    assert isinstance(entry["reasons"], dict) and entry["reasons"]
    assert sum(entry["reasons"].values()) == entry["elements"]
    assert loaded["summary"]["wall"]["snapped"] == 1 and loaded["status"] == "ok"
    rejected = [
        item
        for item in loaded["elements"]
        if item["type"] == "wall_floor" and not item["snapped"]
    ]
    assert (
        rejected
    )  # the wall runs without a junction line are reported as rejected, with a reason
    assert all(isinstance(item["reason"], str) and item["reason"] for item in rejected)
    snapped = next(
        item
        for item in loaded["elements"]
        if item["type"] == "wall_floor" and item["snapped"]
    )
    assert snapped["base"].startswith("wall:")  # applied through the base element
    base_entry = next(
        item for item in loaded["elements"] if item["id"] == snapped["base"]
    )
    assert base_entry["snapped"] and base_entry["evidence"] == "wall_floor"


# --------------------------------------------------------------------------------------------------------------
# gate helper and config contract
# --------------------------------------------------------------------------------------------------------------


def test_line_kind_ok_gate_rules():
    element = SnapElement("e", "wall", (0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    lines = lines_from_arrays(
        np.asarray([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]] * 7),
        kind=[
            KIND_UNKNOWN,
            KIND_WALL_FLOOR,
            KIND_WALL_CEILING,
            KIND_JAMB,
            KIND_HEAD,
            KIND_WALL_FLOOR,
            KIND_WALL_FLOOR,
        ],
        kind_share=[0.0, 0.9, 0.9, 0.9, 0.9, 0.6, 0.3],
        n_views=[9, 9, 9, 1, 9, 2, 9],
    )
    # the defaults are a no-op: every line passes, whatever its kind
    default = TypeSettings()
    assert all(_line_kind_ok(element, default, lines, index) for index in range(7))
    # allowed kinds: only the listed kinds pass (an unclassified line never matches a kind-restricted type)
    allowed = TypeSettings(kinds=(KIND_WALL_FLOOR,))
    assert [_line_kind_ok(element, allowed, lines, index) for index in range(5)] == [
        False,
        True,
        False,
        False,
        False,
    ]
    # excluded kinds: the listed kinds fail, unknown and other kinds pass
    excluded = TypeSettings(exclude_kinds=(KIND_JAMB, KIND_HEAD))
    assert [_line_kind_ok(element, excluded, lines, index) for index in range(5)] == [
        True,
        True,
        True,
        False,
        False,
    ]
    # min_kind_share applies to classified lines only, and the bound is inclusive
    share = TypeSettings(min_kind_share=0.6)
    assert _line_kind_ok(
        element, share, lines, 0
    )  # kind unknown, share 0.0: rule does not apply
    assert _line_kind_ok(
        element, share, lines, 5
    )  # share exactly at the threshold passes
    assert not _line_kind_ok(element, share, lines, 6)  # 0.3 < 0.6
    # min_views gates on the independent views of the line, bound inclusive
    views = TypeSettings(min_views=2)
    assert not _line_kind_ok(element, views, lines, 3)  # n_views 1 < 2
    assert _line_kind_ok(element, views, lines, 5)  # n_views exactly 2
    # element meta overrides the type settings (the indoor clones use it)
    meta_element = SnapElement(
        "m",
        "wall",
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        meta={"kinds": (KIND_JAMB,), "min_kind_share": 0.1, "min_views": 0},
    )
    strict = TypeSettings(kinds=(KIND_WALL_FLOOR,), min_kind_share=0.6, min_views=2)
    assert _line_kind_ok(
        meta_element, strict, lines, 3
    )  # meta kinds / share / views win
    assert not _line_kind_ok(meta_element, strict, lines, 1)


def test_default_types_carry_the_kind_contract():
    assert DEFAULT_TYPES["wall_floor"].kinds == (KIND_WALL_FLOOR,)
    assert DEFAULT_TYPES["wall_ceiling"].kinds == (KIND_WALL_CEILING,)
    assert DEFAULT_TYPES["opening_edge"].kinds == (KIND_JAMB, KIND_HEAD)
    for name in ("wall_floor", "wall_ceiling", "opening_edge"):
        assert DEFAULT_TYPES[name].enabled is False  # kind-matched evidence is opt-in
        assert (
            DEFAULT_TYPES[name].min_kind_share == 0.6
            and DEFAULT_TYPES[name].min_views == 2
        )
    for name in ("wall", "opening_jamb"):  # the generic indoor types stay kind-neutral
        settings = DEFAULT_TYPES[name]
        assert settings.kinds == () and settings.exclude_kinds == ()
        assert settings.min_kind_share == 0.0 and settings.min_views == 0
    # settings_from_mapping parses kinds / exclude_kinds from config data
    parsed = settings_from_mapping(
        {
            "enabled": True,
            "types": {
                "wall": {"kinds": [KIND_WALL_FLOOR], "exclude_kinds": [KIND_JAMB]}
            },
        }
    )
    assert parsed.type("wall").kinds == (KIND_WALL_FLOOR,) and parsed.type(
        "wall"
    ).exclude_kinds == (KIND_JAMB,)


def test_free_space_veto_rejects_kind_evidence(tmp_path):
    """The optional free_space callback vetoes a kind snap that would land on observed free space."""
    plan = _plan()
    layers, openings, rooms, pieces, bodies = plan
    outcome = _run(
        _wall_floor_line(),
        tmp_path,
        _settings(wall_floor=dict(_WALL_FLOOR_ON)),
        plan=plan,
        free_space=lambda points: np.ones(len(points), dtype=bool),
    )
    assert not outcome.applied
    clone = next(
        item
        for item in outcome.decisions
        if item.type == "wall_floor" and item.candidates > 0
    )
    assert not clone.snapped and clone.reason == "free_space"
    assert not any(item.snapped for item in outcome.decisions if item.type == "wall")
    assert outcome.rooms[0].equals_exact(rooms[0], 0.0)
    assert outcome.layers == layers
